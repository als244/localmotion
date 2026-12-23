"""Sequence boundaries and attention geometry for packed decoder inputs."""

from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
from torch.nn import functional as F

SequenceLengths = Sequence[int] | torch.Tensor | None

_sequence_length_bound: ContextVar[int | None] = ContextVar(
    "sequence_length_bound", default=None
)


@contextmanager
def sequence_length_bound(maximum: int | None):
    """Use the declared per-sequence bound while capturing a prepared graph.

    This affects kernel launch geometry only. Actual lengths and offsets remain
    input tensors. The build config records this bound in artifact identity.
    """
    token = _sequence_length_bound.set(maximum)
    try:
        yield
    finally:
        _sequence_length_bound.reset(token)


@torch.compiler.assume_constant_result
def bounded_sequence_length(capacity: int) -> int:
    maximum = _sequence_length_bound.get()
    return capacity if maximum is None else min(capacity, maximum)


def context_kwargs(context):
    """Keep the ordinary call signature for interchangeable single-rank layers."""
    return {} if context is None else {"context": context}


def attention_metadata(
    tokens: torch.Tensor,
    sequence_lengths: SequenceLengths,
    *,
    capacity: int,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return flattened positions and validated causal sequence lengths."""

    if tokens.ndim != 2:
        raise ValueError("tokens must have shape [batch, sequence]")
    batch, sequence = tokens.shape
    if sequence_lengths is None:
        lengths = (sequence,) * batch
        positions = torch.arange(sequence, device=tokens.device).repeat(batch)
    else:
        lengths = tuple(int(length) for length in sequence_lengths)
        if not lengths or any(length <= 0 for length in lengths):
            raise ValueError("sequence lengths must be positive")
        if batch != 1 or sequence != sum(lengths):
            raise ValueError("packed tokens must have shape [1, sum(sequence_lengths)]")
        positions = torch.cat(
            [torch.arange(length, device=tokens.device) for length in lengths]
        )
    if max(lengths) > capacity:
        raise ValueError(
            f"sequence length {max(lengths)} exceeds rotary capacity {capacity}"
        )
    return positions, lengths


class ContextLengths(NamedTuple):
    """Logical document lengths and peer boundaries relative to this rank."""

    lengths: torch.Tensor
    boundaries: torch.Tensor
    history: torch.Tensor | None = None


class Packing(NamedTuple):
    """Where the packed sequences are, in the form attention reads."""

    #: Each token's position within its own sequence.
    positions: torch.Tensor
    #: Cumulative sequence offsets along the token axis, int32.
    cu_seqlens: torch.Tensor
    #: A bound on the longest sequence.
    max_seqlen: int
    #: The lengths as integers when they are structure; ``None`` when data.
    lengths: tuple[int, ...] | None
    context_size: int = 1
    context_rank: torch.Tensor | None = None
    history: torch.Tensor | None = None

    def global_positions(self):
        """Positions of every packed row for operators that redistribute heads."""
        if self.context_size == 1:
            return self.positions
        rows = torch.arange(
            self.positions.numel() * self.context_size,
            dtype=torch.int32,
            device=self.positions.device,
        )
        owners = torch.searchsorted(self.cu_seqlens[1:], rows, right=True)
        return (rows - self.cu_seqlens[owners]).long()

    def linear_metadata(self, tokens, sequence_lengths):
        """Recurrences run on complete sequences and a subset of heads."""
        import mlops

        if isinstance(sequence_lengths, ContextLengths):
            # Only numel and device are used to bound the chunk table. Expand
            # the descriptor without copying tokens or reading rank data back.
            return mlops.prepare_packed_sequence_metadata(
                sequence_lengths.lengths, tokens.expand(self.context_size, -1)
            )
        return mlops.prepare_packed_sequence_metadata(
            sequence_lengths if self.lengths is None else self.lengths, tokens
        )

    def attention(self, query, key, value):
        import mlops

        if self.context_size == 1:
            return mlops.flash_attention(
                query, key, value, self.cu_seqlens, self.max_seqlen
            )
        from mlops.context_parallel import context_attention

        return context_attention(
            query,
            key,
            value,
            self.cu_seqlens,
            self.max_seqlen,
            size=self.context_size,
            name="context",
        )


def packed_metadata(
    tokens: torch.Tensor,
    sequence_lengths: SequenceLengths,
    *,
    capacity: int,
) -> Packing:
    """Return the packing of ``tokens`` that attention and rotation read.

    Integer lengths, or ``None`` for one sequence per row, are structure: they
    are read as ``attention_metadata`` reads them, and a captured graph holds
    them as constants. A one-dimensional integer tensor is data -- the lengths
    of the sequences packed into ``[1, T]`` tokens, zero-padded to a fixed
    size -- so one captured graph serves every packing. It is int32 on the
    tokens' device, which is what attention reads, so nothing converts it. Its
    values stay on the device: the caller guarantees they sum to ``T`` and
    none exceeds ``capacity``.
    """

    capacity = bounded_sequence_length(capacity)
    context_size = 1
    boundaries = history = None
    if isinstance(sequence_lengths, ContextLengths):
        sequence_lengths, boundaries, history = sequence_lengths
        context_size = boundaries.shape[0] - 1
    if not isinstance(sequence_lengths, torch.Tensor):
        positions, lengths = attention_metadata(
            tokens, sequence_lengths, capacity=capacity
        )
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=tokens.device)
        return Packing(positions, cu_seqlens, max(lengths), lengths)
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise ValueError("tokens packed by a lengths tensor must have shape [1, T]")
    if (
        sequence_lengths.ndim != 1
        or sequence_lengths.dtype != torch.int32
        or sequence_lengths.device != tokens.device
    ):
        raise ValueError("a lengths tensor must be one-dimensional int32 beside tokens")
    ends = torch.cumsum(sequence_lengths, 0, dtype=torch.int32)
    token = torch.arange(tokens.shape[1], dtype=torch.int32, device=tokens.device)
    if boundaries is not None:
        token = token - boundaries[0]
    # A repeated end is an empty sequence, which owns no token.
    sequence = torch.searchsorted(ends, token, right=True)
    positions = (token - (ends - sequence_lengths)[sequence]).long()
    cu_seqlens = F.pad(ends, (1, 0))
    # Native variable-length GQA has a max_seqlen=1 specialization that assumes
    # every reserved sequence slot owns a token. Tensor metadata deliberately
    # retains empty slots. A conservative kernel length bound of two selects
    # the general varlen path; actual token positions, rotary indices and the
    # scheduled input capacity stay unchanged.
    bound = max(2, min(capacity, tokens.shape[1] * context_size))
    rank = None if boundaries is None else (-boundaries[:1] // tokens.shape[1]).long()
    return Packing(positions, cu_seqlens, bound, None, context_size, rank, history)
