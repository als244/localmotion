"""Hugging Face tensor layouts: direct, concatenated, permuted and expert banks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import prod

import torch
from mlops.sequential_moe.precision.safetensors import SafeTensors


@dataclass(frozen=True)
class Source:
    """The checkpoint tensors a parameter is made of, and how."""

    keys: tuple[str, ...]
    assemble: Callable[[list[torch.Tensor]], torch.Tensor] | None = None
    copy_range: Callable[[SafeTensors, int, torch.Tensor], None] | None = None
    # File keys in flat destination order. Custom transforms keep copy_range.
    flat_keys: tuple[str, ...] | None = None

    shape: tuple[int, ...] | None = None
    # Large banks can identify the file tensors touched by one destination slice.
    release_keys: Callable[[int, int], Sequence[str]] | None = None

    inverse: Callable[[torch.Tensor], Iterable[torch.Tensor]] | None = None

    def split(self, value: torch.Tensor):
        """Yield file tensors in the same order as the import mapping."""
        if self.inverse is None:
            if self.assemble is not None or len(self.keys) != 1:
                raise ValueError(f"no inverse for checkpoint transform {self.keys}")
            yield self.keys[0], value
            return
        yield from zip(self.keys, self.inverse(value), strict=True)

    def geometry(self, reader):
        return (
            self.shape
            if self.shape is not None
            else tuple(self.read(reader, meta=True).shape)
        )

    def read(self, reader: SafeTensors, *, meta: bool = False) -> torch.Tensor:
        values = [
            reader.tensor(key, meta=True) if meta else reader.tensor(key)
            for key in self.keys
        ]
        if self.assemble is None:
            if len(values) != 1:
                raise ValueError("several tensors need an assembly")
            return values[0]
        return self.assemble(values)

    def copy_into(
        self, reader: SafeTensors, offset: int, destination: torch.Tensor
    ) -> None:
        """Copy a flat output range without assembling the complete parameter."""
        if (
            destination.device.type != "cpu"
            or destination.ndim != 1
            or not destination.is_contiguous()
        ):
            raise ValueError(
                "checkpoint destination must be a flat contiguous CPU buffer"
            )
        if offset < 0 or offset + destination.numel() > prod(self.geometry(reader)):
            raise ValueError("checkpoint slice leaves tensor bounds")
        try:
            if self.copy_range is not None:
                self.copy_range(reader, offset, destination)
            elif self.assemble is None and len(self.keys) == 1:
                reader.copy_into(self.keys[0], offset, destination)
            else:
                raise ValueError(
                    "checkpoint transform has no bounded copy implementation"
                )
        finally:
            keys = (
                self.keys
                if self.release_keys is None
                else self.release_keys(offset, destination.numel())
            )
            for key in keys:
                reader.release_pages(key)


def tensor(key: str) -> Source:
    return Source((key,), flat_keys=(key,))


def concatenated(
    *keys: str, dim: int = 0, sizes: tuple[int, ...] | None = None
) -> Source:
    """Several tensors joined along ``dim``, in the order given."""
    from .ranges import copy_parts

    def inverse(value):
        if sizes is None and value.size(dim) % len(keys):
            raise ValueError("unequal projections need explicit split sizes")
        return value.split(
            sizes or (value.size(dim) // len(keys),) * len(keys), dim=dim
        )

    parts = tuple(tensor(key) for key in keys)
    return Source(
        tuple(keys),
        lambda values: torch.cat(values, dim=dim),
        (lambda reader, offset, target: copy_parts(parts, reader, offset, target))
        if dim == 0
        else None,
        flat_keys=tuple(keys) if dim == 0 else None,
        inverse=inverse,
    )


def permuted(key: str, permute: Callable[[torch.Tensor], torch.Tensor]) -> Source:
    return Source((key,), lambda values: permute(values[0]))


def bank(experts: Sequence[Source]) -> Source:
    """A ``[E, ...]`` bank stacked from one source per expert."""
    keys = tuple(key for expert in experts for key in expert.keys)
    counts = [len(expert.keys) for expert in experts]

    def assemble(values: list[torch.Tensor]) -> torch.Tensor:
        parts, start = [], 0
        for expert, count in zip(experts, counts, strict=True):
            chunk = values[start : start + count]
            start += count
            parts.append(expert.assemble(chunk) if expert.assemble else chunk[0])
        return torch.stack(parts, dim=0)

    from .ranges import copy_parts

    return Source(
        keys,
        assemble,
        lambda reader, offset, target: copy_parts(experts, reader, offset, target),
        inverse=lambda value: (
            part
            for expert, row in zip(experts, value, strict=True)
            for _, part in expert.split(row)
        ),
        flat_keys=keys
        if all(part.flat_keys == part.keys for part in experts)
        else None,
    )


def deinterleaved(key: str, heads: int) -> Source:
    from .ranges import copy_deinterleaved

    return Source(
        (key,),
        lambda values: deinterleave_heads(values[0], heads),
        lambda reader, offset, target: copy_deinterleaved(
            reader.tensor(key), heads, offset, target
        ),
        inverse=lambda value: (
            value.reshape(2, heads, -1, value.shape[1])
            .transpose(0, 1)
            .reshape_as(value),
        ),
    )


def deinterleave_heads(weight: torch.Tensor, heads: int) -> torch.Tensor:
    """Rows ordered ``(head, half)`` as Hugging Face's gated attention keeps
    query and gate per head, to ``(half, head)``: all queries, then all
    gates."""

    rows, width = weight.shape
    return (
        weight.view(heads, 2, rows // (2 * heads), width)
        .transpose(0, 1)
        .reshape(rows, width)
    )
