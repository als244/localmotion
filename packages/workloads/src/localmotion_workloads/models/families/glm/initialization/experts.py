"""Map a local expert shard onto the checkpoint's global, bounded tensor reader."""

import math
from dataclasses import replace

import torch

from localmotion.checkpoint.initialization import validate_chunk, validate_range


class Initialize:
    def __init__(self, base, *, rank, ranks):
        self.base, self.rank, self.ranks = base, rank, ranks
        self.checkpoint_ranges = (
            self._ranges if callable(getattr(base, "checkpoint_ranges", None)) else None
        )

    def _mapped(self, request):
        name = request.name.removeprefix("master.")
        mapped = name
        if mapped not in self.base.geometry and mapped.endswith("._data"):
            mapped = mapped.removesuffix("._data")
        shape, dtype = self.base.geometry[mapped]
        shift = 0
        if ".mlp.experts." in name and not (
            shape[0] == 1 and mapped.endswith((".lora_gate_up_a", ".lora_down_b"))
        ):
            if shape[0] % self.ranks:
                raise ValueError("checkpoint expert axis does not divide over workers")
            expected = (shape[0] // self.ranks, *shape[1:])
            shift = self.rank * math.prod(expected)
        else:
            expected = shape
        if tuple(request.shape) != tuple(expected):
            raise ValueError(f"local checkpoint geometry differs for {request.name}")
        return replace(
            request,
            name=mapped,
            shape=shape,
            dtype=dtype,
            offset=request.offset + shift,
            storage_elements=math.prod(shape),
            region_offset=request.region_offset + shift,
        )

    def _ranges(self, request, elements):
        validate_range(request, elements)
        mapped = self._mapped(request)
        if request.dtype != mapped.dtype:
            return None
        return self.base.checkpoint_ranges(mapped, elements)

    def __call__(self, request, destination):
        validate_chunk(request, destination)
        mapped_request = self._mapped(request)
        dtype = mapped_request.dtype
        if dtype == destination.dtype:
            self.base(mapped_request, destination)
        elif dtype in (torch.float32, torch.bfloat16) and destination.dtype in (
            torch.float32,
            torch.bfloat16,
        ):
            scratch = torch.empty(destination.shape, dtype=dtype)
            self.base(mapped_request, scratch)
            destination.copy_(scratch)
        else:
            raise ValueError(
                f"unsupported checkpoint dtype conversion for {request.name}"
            )
