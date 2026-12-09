"""Per-stream, zero-centered RMS normalization and Qwen4 gated residuals."""

import torch
from torch import nn
from torch.nn import functional as F

from ..moe.initialization import Linear


class GroupNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config.d_model
        self.epsilon = config.norm_epsilon
        self.weight = nn.Parameter(torch.zeros(config.hc_count * self.width))

    def forward(self, value):
        streams = value.float().unflatten(-1, (-1, self.width))
        normed = streams * torch.rsqrt(
            streams.square().mean(-1, keepdim=True) + self.epsilon
        )
        return (normed.flatten(-2) * (1 + self.weight.float())).to(value.dtype)


class HyperConnection(nn.Module):
    def __init__(self, config, *, inject=True):
        super().__init__()
        self.streams = config.hc_count
        width = config.d_model * self.streams
        self.hc_norm = GroupNorm(config)
        self.input_mix_weight_down = Linear(
            width, config.hc_lowrank, std=config.initializer_range
        )
        self.input_mix_weight_up = Linear(
            config.hc_lowrank, width, std=config.initializer_range
        )
        self.block_inject_weight = (
            Linear(width, self.streams, std=config.initializer_range)
            if inject
            else None
        )

    def forward(self, residual):
        normed = self.hc_norm(residual)
        factors = F.silu(self.input_mix_weight_down(normed) / self.streams)
        mixed = (
            (self.input_mix_weight_up(factors).sigmoid() * normed)
            .unflatten(-1, (self.streams, -1))
            .mean(-2)
        )
        if self.block_inject_weight is None:
            return mixed
        return mixed, 2 * (self.block_inject_weight(normed) / self.streams).sigmoid()


def inject(residual, update, weights):
    return residual + (update.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
