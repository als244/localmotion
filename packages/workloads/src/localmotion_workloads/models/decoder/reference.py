"""Pure PyTorch operations used by reference decoders."""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """Last-dimension RMS normalization with FP32 reduction. A zero-centered
    norm keeps its weight as an offset from one, as Qwen 3.5 does, and
    multiplies by ``1 + weight`` in float32 before the cast."""

    def __init__(
        self, width: int, *, epsilon: float = 1e-5, zero_centered: bool = False
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))
        self.epsilon = float(epsilon)
        self.zero_centered = bool(zero_centered)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise in place, so the values land wherever the
        parameter already lives."""

        with torch.no_grad():
            self.weight.fill_(0.0 if self.zero_centered else 1.0)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        source = value.float()
        scale = torch.rsqrt(source.square().mean(dim=-1, keepdim=True) + self.epsilon)
        if self.zero_centered:
            return (source * scale * (1 + self.weight.float())).to(value.dtype)
        return ((source * scale).to(value.dtype) * self.weight).to(value.dtype)


class GatedRMSNorm(RMSNorm):
    """RMS normalization followed by a SiLU gate."""

    # A gate is a second input, so this deliberately does not accept what
    # RMSNorm accepts. The base class is here for the normalization itself.
    def forward(  # type: ignore[override]
        self, value: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        normalized = super().forward(value)
        return (normalized.float() * F.silu(gate.float())).to(value.dtype)


def causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: tuple[int, ...],
) -> torch.Tensor:
    """Grouped-query causal attention over flattened independent sequences."""

    batch, sequence, query_heads, head_width = query.shape
    key_heads = key.shape[2]
    if query_heads % key_heads:
        raise ValueError("query head count must be divisible by key head count")
    key = key.repeat_interleave(query_heads // key_heads, dim=2)
    value = value.repeat_interleave(query_heads // key_heads, dim=2)
    if len(lengths) == batch and len(set(lengths)) == 1 and lengths[0] == sequence:
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=True,
        )
        return attended.transpose(1, 2)

    flat_query = query.reshape(batch * sequence, query_heads, head_width)
    flat_key = key.reshape(batch * sequence, query_heads, head_width)
    flat_value = value.reshape(batch * sequence, query_heads, head_width)
    outputs: list[torch.Tensor] = []
    offset = 0
    for length in lengths:
        stop = offset + length
        attended = F.scaled_dot_product_attention(
            flat_query[offset:stop].transpose(0, 1).unsqueeze(0),
            flat_key[offset:stop].transpose(0, 1).unsqueeze(0),
            flat_value[offset:stop].transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        outputs.append(attended.squeeze(0).transpose(0, 1))
        offset = stop
    return torch.cat(outputs, dim=0).view(batch, sequence, query_heads, head_width)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU with the BF16 rounding point used by the qualification workloads."""

    return F.silu(gate.float()).to(gate.dtype) * up


def l2_normalize(value: torch.Tensor, *, epsilon: float = 1e-6) -> torch.Tensor:
    """Last-dimension L2 normalization with FP32 reduction."""

    source = value.float()
    scale = torch.rsqrt(source.square().sum(dim=-1, keepdim=True) + epsilon)
    return (source * scale).to(value.dtype)
