"""Bounded reads of Qwen block-FP8 expert banks, scales and floating weights."""

from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import prod

import torch

from localmotion_workloads.initialization.checkpoint import Source


def scaled_matrices(reader, pairs, shape, *, scalar=False):
    """Decode touched FP8 rows with their checkpoint scales into a destination range."""
    keys = tuple(dict.fromkeys(key for pair in pairs for key in pair))
    ends = tuple(accumulate(prod(reader.info[key]["shape"]) for key, _ in pairs))
    if not ends or ends[-1] != prod(shape):
        raise ValueError("quantized projection shapes differ from destination")

    def copy_range(source, offset, destination):
        start = 0
        index = bisect_right(ends, offset)
        while start < destination.numel():
            key, scale_key = pairs[index]
            inner = offset - (ends[index - 1] if index else 0)
            data = source.tensor(key)
            scale = source.tensor(scale_key)
            width = data.shape[1]
            take = min(ends[index] - offset, destination.numel() - start)
            # Bound scratch to 256 rows, including for the largest embedding shards.
            written = 0
            while written < take:
                first, col = divmod(inner + written, width)
                n = min(take - written, 256 * width - col)
                stop = first + -(-(col + n) // width)
                values = data[first:stop].float()
                if scalar:
                    values.mul_(scale)
                else:
                    scales = scale[torch.arange(first, stop) // 128]
                    values.mul_(scales.repeat_interleave(128, dim=1)[:, :width])
                destination[start + written : start + written + n].copy_(
                    values.flatten()[col : col + n]
                )
                written += n
            start += take
            offset += take
            index += 1

    def assemble(values):
        parts = dict(zip(keys, values, strict=True))
        decoded = []
        for key, scale_key in pairs:
            data, scale = parts[key], parts[scale_key]
            if not scalar:
                scale = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[
                    : data.shape[0], : data.shape[1]
                ]
            decoded.append((data.float() * scale).flatten())
        return torch.cat(decoded).reshape(shape)

    def release_keys(offset, count):
        if not count:
            return ()
        first, stop = bisect_right(ends, offset), bisect_left(ends, offset + count) + 1
        return tuple(dict.fromkeys(key for pair in pairs[first:stop] for key in pair))

    return Source(keys, assemble, copy_range, shape=shape, release_keys=release_keys)


def experts(reader, prefix, rest, config):
    bank_name, _, component = rest.removeprefix("moe.experts.").partition(".")
    if bank_name not in ("gate_up_weight", "down_weight"):
        raise ValueError(f"unsupported Qwen routed expert bank {bank_name}")
    up = bank_name == "gate_up_weight"
    projections = ("gate_proj", "up_proj") if up else ("down_proj",)
    matrices = tuple(
        f"{prefix}mlp.experts.{i}.{projection}"
        for i in range(config.n_experts)
        for projection in projections
    )
    rows, width = (
        (2 * config.d_ff_expert, config.d_model)
        if up
        else (config.d_model, config.d_ff_expert)
    )
    if component:
        suffix = {"_data": ".weight", "_scale": ".weight_scale_inv"}[component]
        keys = tuple(p + suffix for p in matrices)
        matrix_rows = rows // len(projections)
        if component == "_scale":
            matrix_rows, width = -(-matrix_rows // 128), -(-width // 128)
        shape = (config.n_experts, len(projections) * matrix_rows, width)
        for key in keys:
            if tuple(reader.info.get(key, {}).get("shape", ())) != (matrix_rows, width):
                raise ValueError(f"unexpected expert component shape for {key}")

        size = matrix_rows * width

        def copy_range(source, offset, destination):
            # Jump to the first touched projection, including rank-local slices.
            written = 0
            while written < destination.numel():
                index, inner = divmod(offset + written, size)
                count = min(size - inner, destination.numel() - written)
                source.copy_into(
                    keys[index], inner, destination.narrow(0, written, count)
                )
                written += count

        def release_keys(offset, count):
            return keys[offset // size : -(-(offset + count) // size)] if count else ()

        return Source(
            keys,
            lambda values: torch.cat(values).reshape(shape),
            copy_range,
            flat_keys=keys,
            shape=shape,
            release_keys=release_keys,
        )
    return scaled_matrices(
        reader,
        [(p + ".weight", p + ".weight_scale_inv") for p in matrices],
        (config.n_experts, rows, width),
    )
