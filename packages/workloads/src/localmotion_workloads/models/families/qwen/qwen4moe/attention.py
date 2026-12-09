"""Qwen sparse attention over complete compressed blocks and the unfinished tail."""

import mlops
import torch
from torch import nn
from torch.nn import functional as F

from ..moe.attention import Attention, rms_norm
from ..moe.initialization import Linear


class Indexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.index_qk_proj = Linear(
            config.d_model,
            (config.indexer_n_heads + 1) * config.indexer_head_dim,
            std=config.initializer_range,
        )
        self.q_layernorm = rms_norm(config.indexer_head_dim, config)
        self.k_layernorm = rms_norm(config.indexer_head_dim, config)

    def project(self, hidden, positions, rotary):
        c = self.config
        batch, sequence, _ = hidden.shape
        r = c.indexer_compress_ratio
        projected = self.index_qk_proj(hidden).unflatten(-1, (-1, c.indexer_head_dim))
        q, k = projected[:, :, :-1], projected[:, :, -1]
        q = mlops.partial_rope(
            self.q_layernorm(q),
            positions.flatten(),
            c.rope_base,
            c.rotary_width,
            rotary.cosine,
            rotary.sine,
        )
        token = torch.arange(sequence, device=k.device)
        # Two successive complete block ends are at least r tokens apart,
        # even when a packed sequence starts in the middle of a physical tile.
        ends = torch.where((positions + 1) % r == 0, token, -1)
        ends = F.pad(ends, (0, -sequence % r), value=-1).unflatten(-1, (-1, r)).amax(-1)
        starts = (ends - r + 1).clamp_min(0)
        offsets = torch.arange(r, device=k.device)
        batch_index = torch.arange(batch, device=k.device)
        rows = (starts.unsqueeze(-1) + offsets).clamp_max(sequence - 1)
        pooled = k[batch_index[:, None, None], rows].float().mean(2).to(k.dtype)
        pooled = mlops.partial_rope(
            self.k_layernorm(pooled).unsqueeze(2),
            positions.gather(1, starts).flatten(),
            c.rope_base,
            c.rotary_width,
            rotary.cosine,
            rotary.sine,
        )
        return q, pooled.squeeze(2), ends


class SparseAttention(Attention):
    def __init__(self, config):
        super().__init__(config)
        self.indexer = Indexer(config)

    def attend(self, hidden, query, key, value, packing, rotary):
        c = self.config
        if packing.max_seqlen < c.indexer_budget + c.indexer_compress_ratio:
            return super().attend(hidden, query, key, value, packing, rotary)
        batch, sequence = hidden.shape[:2]
        positions = packing.positions.reshape(batch, sequence)
        with torch.no_grad():
            index_q, groups, ends = self.indexer.project(hidden, positions, rotary)
            starts = mlops.select_compressed_blocks(
                index_q,
                groups,
                ends,
                positions,
                c.indexer_compress_ratio,
                c.indexer_budget,
            )
        return mlops.selected_block_attention(
            query, key, value, starts, c.indexer_compress_ratio
        )
