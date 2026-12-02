"""Ordinary model parameters and projection composition around stateless ops."""

from contextlib import nullcontext

import torch
from torch import nn


def without_autocast(value):
    """Suppress implicit casts; avoid redundant regions during whole-model export.

    The caller still chooses tensor dtypes explicitly.
    """
    device_type = value.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def linear(inputs, outputs, config, device):
    module = nn.Linear(
        inputs,
        outputs,
        bias=False,
        device=device,
        dtype=getattr(torch, str(config.dtype).removeprefix("torch.")),
    )
    nn.init.normal_(module.weight, std=config.initializer_range)
    return module


class RMSNorm(nn.Module):
    def __init__(self, width, config, device):
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(
                width,
                device=device,
                dtype=getattr(torch, str(config.dtype).removeprefix("torch.")),
            )
        )
        self.eps = config.rms_norm_eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        return self.weight * normalized.to(x.dtype)
