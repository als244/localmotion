"""Bounded initialization for expert parallelism: the values a seed gives the
default implementation, whatever the ranks.

Dense tensors come from the catalog initializer under their own names. An
expert-parallel layer's tensors hold what that initializer draws for the same
model without expert parallelism:

``router.weight``
    the router's weight.
``gate_up_weight``
    this rank's experts of the gate/up bank. The layer keeps each gate row
    beside its up row; the default bank holds an expert's gate rows and then
    its up rows, so row ``2j`` here is gate row ``j`` there and row ``2j + 1``
    is up row ``j``.
``down_weight``
    this rank's experts of the down bank.

A rank owns a contiguous run of experts, so its bank is a slice of the full
one. The seed, a tensor's name and an element's place in the full tensor decide
every value; the number of ranks and the choice of implementation do not.
"""

import math
from dataclasses import replace

import torch

from localmotion.artifacts.tensors import TensorChunk
from localmotion.checkpoint.file_ranges import read_file_rows
from localmotion.checkpoint.initialization import fill_generated, validate_chunk
from localmotion_workloads.models.expert_names import current_name, seed_name


class Initialize:
    def __init__(self, catalog_initializer, *, expert_rank, ranks, std, router_dtype):
        self.catalog = catalog_initializer
        self.expert_rank, self.ranks = expert_rank, ranks
        self.std, self.router_dtype = std, router_dtype

    def __call__(self, request, destination):
        # Quack exposes physical BF16 payloads under logical FP32 parameters.
        # A packed compute weight and its master are requested separately; both
        # take the same values at payload precision, even when their chunks
        # differ, so the first update starts from the loaded weight.
        name = current_name(
            self.catalog.family,
            request.name.removeprefix("master.").removesuffix("._data"),
        )
        request = replace(request, name=name)
        if name.endswith(".moe.router.weight"):
            validate_chunk(request, destination)
            self._draw(
                name, request.shape, request.offset, destination, self.router_dtype
            )
            return
        if ".moe.experts." not in name:
            self.catalog(request, destination)
            return
        validate_chunk(request, destination)
        if name.endswith(".down_weight"):
            self._draw(
                name,
                self._full(request.shape),
                self.expert_rank * math.prod(request.shape) + request.offset,
                destination,
                torch.bfloat16,
            )
        elif name.endswith(".gate_up_weight"):
            self._gate_up(name, request, destination)
        else:
            # Tensors the default implementation lays out differently keep
            # their own names. They are the same on every rank.
            fill_generated(
                request, destination, sample=self._normal, seed=self.catalog.seed
            )

    def _full(self, shape):
        return (shape[0] * self.ranks, *shape[1:])

    def _draw(self, name, shape, offset, destination, payload):
        """Fill ``destination`` from the default implementation's ``name``,
        rounded to the layer's payload precision."""
        fill_generated(
            TensorChunk(
                name, tuple(shape), destination.dtype, offset, math.prod(shape)
            ),
            destination,
            sample=lambda *where: self.catalog.values(*where).to(payload),
            seed=self.catalog.seed,
            seed_name=seed_name(self.catalog.family, name),
            block_elements=self.catalog.block_elements,
        )

    def _gate_up(self, name, request, destination):
        _, rows, width = request.shape
        if rows % 2:
            raise ValueError("a gate/up bank needs an even number of rows")
        full, half = self._full(request.shape), rows // 2
        start, stop = request.offset, request.offset + destination.numel()
        # The chunk's whole rows are filled in place; a row it only partly
        # holds, at either end, is cut from a generated copy.
        body = slice(-(-start // width), stop // width)
        whole = destination[body.start * width - start : body.stop * width - start]
        whole = whole.view(-1, width) if body.stop > body.start else None
        first, last = start // width, -(-stop // width)
        row = first
        while row < last:
            expert, begin = divmod(row, rows)
            end = min(rows, begin + last - row)
            base = (self.expert_rank * request.shape[0] + expert) * rows
            for parity, origin in ((0, 0), (1, half)):
                local = range(begin + (parity - begin) % 2, end, 2)
                if not local:
                    continue
                # One expert's run of gate rows, or of up rows: at most half a
                # bank's rows, so the scratch stays far below a chunk.
                values = torch.empty(len(local) * width, dtype=torch.bfloat16)
                self._draw(
                    name,
                    full,
                    (base + origin + local[0] // 2) * width,
                    values,
                    torch.bfloat16,
                )
                values = values.view(len(local), width)
                held = row - begin + local[0]  # The chunk's first of these rows.
                for index, flat in (
                    (0, held),
                    (len(local) - 1, held + 2 * (len(local) - 1)),
                ):
                    if body.start <= flat < body.stop:
                        continue
                    low, high = max(start, flat * width), min(stop, (flat + 1) * width)
                    destination[low - start : high - start].copy_(
                        values[index, low - flat * width : high - flat * width]
                    )
                inside = range(
                    max(0, -(-(body.start - held) // 2)),
                    min(len(local), -(-(body.stop - held) // 2)),
                )
                if whole is not None and inside:
                    target = held + 2 * inside.start - body.start
                    whole[target : target + 2 * len(inside) : 2].copy_(
                        values[inside.start : inside.stop]
                    )
            row += end - begin

    def _normal(self, name, shape, start, stop, generator):
        values = torch.empty(stop - start, dtype=torch.float32).normal_(
            std=self.std, generator=generator
        )
        return values.to(torch.bfloat16)


class ShardedCheckpoint:
    """Read rank-owned experts from the ordinary global checkpoint or adapter seed.

    Native block FP8 preserves checkpoint order so every 128-row scale still
    covers its original rows. BF16 Quack banks and gate/up LoRA B use adjacent
    gate/up rows. The other tensors retain their ordinary decoder coordinates.
    """

    def __init__(
        self, base, *, rank, ranks, native_banks=(), bf16_masters=(), shared_outer=False
    ):
        self.base, self.rank, self.ranks = base, rank, ranks
        self.native_banks = frozenset(native_banks)
        self.bf16_masters = frozenset(bf16_masters)
        self.shared_outer = shared_outer

    def _map(self, request):
        name = request.name.removeprefix("master.")
        logical = name.removesuffix("._data").removesuffix("._scale")
        if logical not in self.native_banks:
            name = name.removesuffix("._data")
        if ".moe.experts." not in name or (
            self.shared_outer and logical.endswith((".lora_gate_up_a", ".lora_down_b"))
        ):
            return replace(request, name=name), False
        local_experts, *rest = request.shape
        shape = (local_experts * self.ranks, *rest)
        shift = self.rank * math.prod(request.shape)
        interleaved = logical.endswith(".lora_gate_up_b") or (
            logical.endswith(".gate_up_weight") and logical not in self.native_banks
        )
        return replace(
            request,
            name=name,
            shape=shape,
            storage_elements=math.prod(shape),
            offset=shift + request.offset,
            region_offset=shift + request.region_offset,
        ), interleaved

    def checkpoint_ranges(self, request, elements):
        from localmotion.checkpoint.initialization import validate_range

        validate_range(request, elements)
        mapped, interleaved = self._map(request)
        ranges = getattr(self.base, "checkpoint_ranges", None)
        if interleaved or ranges is None or request.name in self.bf16_masters:
            return None
        return ranges(mapped, elements)

    def __call__(self, request, destination):
        validate_chunk(request, destination)
        mapped, interleaved = self._map(request)
        if request.name in self.bf16_masters:
            # The rank may own a master shard outside its local compute copy.
            # Match initialization from a BF16 compute weight in that case too.
            for target in destination.split(1 << 16):
                rounded = torch.empty_like(target, dtype=torch.bfloat16)
                self._read(replace(mapped, dtype=rounded.dtype), rounded, interleaved)
                target.copy_(rounded)
                mapped = replace(mapped, offset=mapped.offset + target.numel())
            return
        self._read(mapped, destination, interleaved)

    def _read(self, mapped, destination, interleaved):
        if not interleaved:
            self.base(mapped, destination)
            return
        _, rows, width = mapped.shape
        half = rows // 2
        if rows != 2 * half:
            raise ValueError("gate/up checkpoint requires paired projections")
        if not destination.numel():
            return
        offset = mapped.offset
        pairs_per_read = max(1, (8 << 20) // (width * destination.element_size()))
        ranges = getattr(self.base, "checkpoint_ranges", None)
        while destination.numel():
            expert, local = divmod(offset, rows * width)
            row, column = divmod(local, width)
            pair, lane = divmod(row, 2)
            first = (expert * rows + pair) * width
            if column or lane or destination.numel() < 2 * width:
                take = min(width - column, destination.numel())
                start = first + lane * half * width + column
                self.base(replace(mapped, offset=start), destination[:take])
            else:
                pairs = min(
                    half - pair, destination.numel() // (2 * width), pairs_per_read
                )
                take = 2 * pairs * width
                output = destination[:take].view(pairs, 2, width)
                for lane in range(2):
                    request = replace(mapped, offset=first + lane * half * width)
                    target = output[:, lane]
                    if ranges is not None and read_file_rows(
                        ranges(request, target.numel()), target
                    ):
                        continue
                    # Generated, converted or fragmented rows use the normal
                    # callback with at most one contiguous lane of scratch.
                    scratch = torch.empty(target.shape, dtype=target.dtype)
                    self.base(request, scratch.view(-1))
                    target.copy_(scratch)
                    del scratch
            offset += take
            destination = destination[take:]
