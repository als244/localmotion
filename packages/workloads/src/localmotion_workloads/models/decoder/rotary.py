"""Rotary tables, frequency scaling and reference rotation."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn


def llama3_frequencies(
    frequency: torch.Tensor, scaling: Mapping[str, float]
) -> torch.Tensor:
    """Llama 3's rotary scaling: a wavelength beyond the original context
    divided by ``low_freq_factor`` is slowed by ``factor``, one within the
    context divided by ``high_freq_factor`` is kept, and the band between is
    blended linearly in the ratio of the context to the wavelength."""

    factor = float(scaling["factor"])
    low = float(scaling["low_freq_factor"])
    high = float(scaling["high_freq_factor"])
    original = float(scaling["original_max_position_embeddings"])
    wavelength = 2 * math.pi / frequency
    slowed = torch.where(wavelength > original / low, frequency / factor, frequency)
    smooth = (original / wavelength - low) / (high - low)
    blended = (1 - smooth) * slowed / factor + smooth * slowed
    medium = (wavelength <= original / low) & (wavelength >= original / high)
    return torch.where(medium, blended, slowed)


class RotaryEmbedding(nn.Module):
    """Caller-owned, fixed-capacity FP32 rotary tables, with Llama 3's
    frequency scaling when a model asks for it."""

    # register_buffer leaves no type behind for the assignments in _apply.
    cosine: torch.Tensor
    sine: torch.Tensor

    def __init__(
        self,
        width: int,
        *,
        base: float,
        capacity: int,
        scaling: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        if width <= 0 or width % 2:
            raise ValueError("rotary width must be a positive even integer")
        if capacity <= 0:
            raise ValueError("rotary capacity must be positive")
        self.width = int(width)
        self.base = float(base)
        self.capacity = int(capacity)
        self.scaling = None if scaling is None else dict(scaling)
        table = torch.empty(capacity, width, dtype=torch.float32)
        self.register_buffer("cosine", table, persistent=False)
        self.register_buffer("sine", table.clone(), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Recompute the tables into the buffers this module already owns.

        The scratch below is one table wide, not one model wide, so this holds
        whatever storage the buffers were given -- host or pool -- rather than
        allocating a second copy of the module's state.
        """

        frequency = 1.0 / (
            self.base
            ** (torch.arange(0, self.width, 2, dtype=torch.float32) / float(self.width))
        )
        if self.scaling is not None:
            frequency = llama3_frequencies(frequency, self.scaling)
        phase = torch.outer(torch.arange(self.capacity, dtype=torch.float32), frequency)
        doubled = torch.cat((phase, phase), dim=-1)
        with torch.no_grad():
            self.cosine.copy_(doubled.cos())
            self.sine.copy_(doubled.sin())

    def _apply(self, function: object, recurse: bool = True) -> RotaryEmbedding:
        super()._apply(function, recurse=recurse)  # type: ignore[no-untyped-call]
        self.cosine = self.cosine.float()
        self.sine = self.sine.float()
        return self

    def select(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cosine[positions], self.sine[positions]


def apply_rotary(
    value: torch.Tensor,
    positions: torch.Tensor,
    rotary: RotaryEmbedding,
) -> torch.Tensor:
    """Rotate the leading configured channels of ``[B,S,H,D]`` input."""

    cosine, sine = rotary.select(positions)
    batch, sequence, _heads, _width = value.shape
    cosine = cosine.view(batch, sequence, 1, -1)
    sine = sine.view(batch, sequence, 1, -1)
    rotary_width = cosine.shape[-1]
    rotating = value[..., :rotary_width].float()
    half = rotary_width // 2
    rotated_half = torch.cat((-rotating[..., half:], rotating[..., :half]), dim=-1)
    rotated = rotating * cosine + rotated_half * sine
    return torch.cat((rotated.to(value.dtype), value[..., rotary_width:]), dim=-1)
