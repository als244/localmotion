"""Frozen, checkpoint-shaped image towers sharing the packed attention path."""

from typing import NamedTuple

import mlops
import torch
from torch import nn
from torch.nn import functional as F

from .config import Vision


def _linear(width, output, bias=True):
    return nn.Linear(width, output, bias=bias, dtype=torch.bfloat16)


class _LayerNorm(nn.LayerNorm):
    """Keep checkpoint keys and use the same row reduction across compiled layouts."""

    def __init__(self, width, eps=1e-6):
        super().__init__(width, eps=eps, dtype=torch.bfloat16)

    def forward(self, x):
        return mlops.layer_norm(x, self.weight, self.bias, self.eps)


def _positions(values, table, indices, weights):
    return values + (F.embedding(indices, table) * weights.unsqueeze(-1)).sum(1).to(
        values.dtype
    )


def frequencies(size):
    return 1.0 / (10000.0 ** (torch.arange(size, dtype=torch.float32) / size))


class AxialTower(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.register_buffer(
            "inv_freq", frequencies(c.width // c.heads // 4), persistent=False
        )

    def phases(self, coords):
        angles = (coords.unsqueeze(-1).float() * self.inv_freq).flatten(1)
        return angles.cos(), angles.sin()


class Attention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec.width
        self.heads = spec.heads
        self.pairwise = spec.cls
        if self.pairwise:
            self.q_proj = _linear(d, d)
            self.k_proj = _linear(d, d)
            self.v_proj = _linear(d, d)
            self.out_proj = _linear(d, d)
        else:
            self.qkv = _linear(d, 3 * d)
            self.proj = _linear(d, d)

    def forward(self, x, phases, offsets):
        if self.pairwise:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        else:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (a.reshape(len(x), self.heads, -1) for a in (q, k, v))
        result = mlops.vision_attention(
            q, k, v, *phases, offsets, len(x), pairwise=self.pairwise
        ).reshape_as(x)
        return self.out_proj(result) if self.pairwise else self.proj(result)


class QwenBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = _LayerNorm(c.width)
        self.attn = Attention(c)
        self.norm2 = _LayerNorm(c.width)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = _linear(c.width, c.intermediate)
        self.mlp.linear_fc2 = _linear(c.intermediate, c.width)

    def forward(self, x, phase, cu):
        x = x + self.attn(self.norm1(x), phase, cu)
        h = F.gelu(self.mlp.linear_fc1(self.norm2(x)), approximate="tanh")
        return x + self.mlp.linear_fc2(h)


class QwenTower(AxialTower):
    def __init__(self, c):
        super().__init__(c)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(
            3, c.width, (2, 16, 16), stride=(2, 16, 16), dtype=torch.bfloat16
        )
        self.pos_embed = nn.Embedding(c.grid**2, c.width, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(QwenBlock(c) for _ in range(c.layers))
        self.merger = nn.Module()
        self.merger.norm = _LayerNorm(c.width)
        self.merger.linear_fc1 = _linear(4 * c.width, c.projection)
        self.merger.linear_fc2 = _linear(c.projection, c.output)

    def forward(
        self,
        tiles,
        vision_positions,
        vision_offsets,
        position_indices,
        position_weights,
    ):
        # A still repeats the same frame twice. Each patch is one full
        # convolution window. Preserve the checkpoint's BF16 bias rounding.
        patch = self.patch_embed.proj
        pixels = ((tiles.float() * 2 - 255) / 255).to(patch.weight.dtype)
        if tiles.ndim == 6:
            pairs = pixels.reshape(-1, 3, 2, 256)
        else:
            pairs = pixels.reshape(-1, 3, 1, 256).expand(-1, -1, 2, -1)
        x = patch(pairs.reshape(-1, 3, 2, 16, 16).contiguous()).flatten(1)
        x = _positions(x, self.pos_embed.weight, position_indices, position_weights)
        phase = self.phases(vision_positions)
        for block in self.blocks:
            x = block(x, phase, vision_offsets)
        grouped = self.merger.norm(x).reshape(len(tiles), -1)
        return self.merger.linear_fc2(F.gelu(self.merger.linear_fc1(grouped)))


class Scale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), 0.1, dtype=torch.bfloat16))

    def forward(self, x):
        return x * self.gamma


class InklingBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_1 = _LayerNorm(c.width, 1e-5)
        self.ln_2 = _LayerNorm(c.width, 1e-5)
        self.self_attn = Attention(c)
        self.mlp = nn.Module()
        self.mlp.c_fc = _linear(c.width, c.intermediate)
        self.mlp.c_proj = _linear(c.intermediate, c.width)
        self.ls_1 = Scale(c.width)
        self.ls_2 = Scale(c.width)

    def forward(self, x, phase, cu):
        x = x + self.ls_1(self.self_attn(self.ln_1(x), phase, cu))
        return x + self.ls_2(self.mlp.c_proj(F.gelu(self.mlp.c_fc(self.ln_2(x)))))


class InklingTower(AxialTower):
    def __init__(self, c):
        super().__init__(c)
        self.backbone = nn.Module()
        e = self.backbone.embeddings = nn.Module()
        e.patch_embedding = _linear(1200, c.width, False)
        e.position_embedding = nn.Parameter(
            torch.randn(c.grid**2, c.width, dtype=torch.bfloat16) * 0.02
        )
        e.class_embedding = nn.Parameter(torch.zeros(c.width, dtype=torch.bfloat16))
        e.cls_position_embedding = nn.Parameter(
            torch.zeros(c.width, dtype=torch.bfloat16)
        )
        self.backbone.ln_pre = _LayerNorm(c.width, 1e-5)
        self.backbone.layers = nn.ModuleList(InklingBlock(c) for _ in range(c.layers))
        self.proj_in = _linear(4 * c.width, c.projection, False)
        self.proj_out = _linear(c.projection, c.output, False)

    def forward(
        self,
        tiles,
        vision_positions,
        vision_offsets,
        position_indices,
        position_weights,
        patch_indices,
        patch_source,
        valid_pixels,
    ):
        e = self.backbone.embeddings
        side = torch.arange(40, device=tiles.device)
        valid = (side[None, :, None] < valid_pixels[:, 0, None, None]) & (
            side[None, None, :] < valid_pixels[:, 1, None, None]
        )
        pixels = (
            (torch.where(valid[..., None], tiles.float(), -1.0) * 2 - 255) / 255
        ).to(e.patch_embedding.weight.dtype)
        patches = pixels.reshape(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1, 1200)
        x = _positions(
            e.patch_embedding(patches),
            e.position_embedding,
            position_indices,
            position_weights,
        )
        cls = e.class_embedding + e.cls_position_embedding
        # Gather into independent rows. Compiled index_copy on an expanded
        # class embedding can alias the zero-stride destinations.
        x = torch.where((patch_source < 0)[:, None], cls, x[patch_source.clamp_min(0)])
        x = self.backbone.ln_pre(x)
        phase = self.phases(vision_positions)
        for block in self.backbone.layers:
            x = block(x, phase, vision_offsets)
        grouped = x[patch_indices].reshape(len(tiles), -1)
        return self.proj_out(F.gelu(self.proj_in(grouped)))


def attach(model, settings):
    c = Vision(**settings.vision)
    if c.kind == "glm":
        from localmotion_workloads.models.families.glm.glm53_flash.model.vision import (
            PackedVisionModel,
        )

        tower = PackedVisionModel(c)
    else:
        tower = InklingTower(c) if c.cls else QwenTower(c)
    model.visual = tower.requires_grad_(False)


def inject(model, embedded, feature_row, **images):
    features = model.visual(**images)
    rows = feature_row.view(*embedded.shape[:-1])
    return torch.where(
        (rows >= 0).unsqueeze(-1),
        features[rows.clamp_min(0)].to(embedded.dtype),
        embedded,
    )


class PackedRotary(NamedTuple):
    cosine: torch.Tensor
    sine: torch.Tensor
    rows: torch.Tensor


def packed_rotary(rotary, mrope, *, packing=None):
    width = rotary.width // 2
    sections = ((width + 2) // 3, (width + 1) // 3, width // 3)
    cos, sin = mlops.interleaved_rope_tables(
        rotary.cosine, rotary.sine, mrope, sections
    )
    if packing is not None and mrope.shape[1] != packing.positions.numel():
        # Global tables also serve compressed keys. Local Q/K projections
        # index only the physical rows belonging to this worker.
        count = packing.positions.numel()
        if (
            packing.context_rank is None
            or mrope.shape[1] != count * packing.context_size
        ):
            raise ValueError("rotary coordinates must cover local or logical rows")
        rows = torch.arange(count, device=mrope.device, dtype=torch.int32)
        rows = rows + packing.context_rank.to(torch.int32) * count
    else:
        rows = torch.arange(mrope.shape[1], device=mrope.device, dtype=torch.int32)
    return PackedRotary(cos, sin, rows)
