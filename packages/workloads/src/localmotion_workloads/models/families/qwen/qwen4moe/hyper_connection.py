"""Per-stream, zero-centered RMS normalization and Qwen4 gated residuals."""

import mlops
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
        streams = value.unflatten(-1, (-1, self.width))
        gain = self.weight.view(-1, self.width)
        return mlops.grouped_rms_norm(
            streams, gain, self.epsilon, zero_centered=True
        ).flatten(-2)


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
        mixed = mlops.qwen4.stream_mix(
            normed.unflatten(-1, (self.streams, -1)),
            self.input_mix_weight_up(factors).unflatten(-1, (self.streams, -1)),
        )
        if self.block_inject_weight is None:
            return mixed
        return mixed, 2 * (self.block_inject_weight(normed) / self.streams).sigmoid()


def inject(residual, update, weights):
    streams = residual.unflatten(-1, (weights.shape[-1], -1))
    return mlops.qwen4.stream_inject(streams, update, weights).flatten(-2)
