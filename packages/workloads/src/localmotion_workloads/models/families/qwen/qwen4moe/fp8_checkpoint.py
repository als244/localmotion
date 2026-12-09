"""Native Qwen4 expert banks and bounded reads into floating master/compute weights."""

from bisect import bisect_right
from itertools import accumulate
from math import prod

import torch

from localmotion_workloads.initialization.checkpoint import (
    Source,
    bank,
    concatenated,
    tensor,
)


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

    return Source(keys, assemble, copy_range, shape=shape)


def experts(reader, prefix, rest, config):
    bank_name, _, component = rest.removeprefix("moe.experts.").partition(".")
    if bank_name not in ("gate_up_weight", "down_weight"):
        raise ValueError(f"unsupported Qwen4 routed expert bank {bank_name}")
    up = bank_name == "gate_up_weight"
    projections = ("gate_proj", "up_proj") if up else ("down_proj",)
    matrices = tuple(
        tuple(f"{prefix}mlp.experts.{i}.{projection}" for projection in projections)
        for i in range(config.n_experts)
    )
    rows, width = (
        (2 * config.d_ff_expert, config.d_model)
        if up
        else (config.d_model, config.d_ff_expert)
    )
    if component:
        suffix = {"_data": ".weight", "_scale": ".weight_scale_inv"}[component]
        return bank(
            tuple(
                concatenated(*(p + suffix for p in group))
                if up
                else tensor(group[0] + suffix)
                for group in matrices
            )
        )
    return scaled_matrices(
        reader,
        [(p + ".weight", p + ".weight_scale_inv") for group in matrices for p in group],
        (config.n_experts, rows, width),
    )
