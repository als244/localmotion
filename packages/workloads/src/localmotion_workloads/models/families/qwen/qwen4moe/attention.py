"""Qwen sparse attention over complete compressed blocks and the unfinished tail."""

import mlops
import torch
from mlops.context_parallel import gather_rows
from torch import nn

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

    def project(self, hidden, positions, rotary, packing=None):
        c = self.config
        r = c.indexer_compress_ratio
        projected = self.index_qk_proj(hidden).unflatten(-1, (-1, c.indexer_head_dim))
        q, k = projected[:, :, :-1], projected[:, :, -1]
        q = mlops.partial_rope(
            self.q_layernorm(q),
            getattr(rotary, "rows", positions.flatten()),
            c.rope_base,
            c.rotary_width,
            rotary.cosine,
            rotary.sine,
        )
        if packing is not None and packing.context_size > 1:
            # Pool after gathering. A document's four-row pool can straddle
            # the rank boundary even when every shard has an aligned size.
            k = gather_rows(k[0], size=packing.context_size, name="context").unsqueeze(
                0
            )
            positions = packing.global_positions().view(1, -1)
        pooled, ends, start_positions = mlops.qwen4.compress_keys(k, positions, r)
        if hasattr(rotary, "rows"):
            # Compression still follows document-local causal order. The
            # rotary table is now packed by physical row, one entry per token.
            start_positions = (ends - r + 1).clamp_min(0)
        pooled = mlops.partial_rope(
            self.k_layernorm(pooled).unsqueeze(2),
            start_positions.flatten(),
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
        size = packing.context_size
        group = "context" if size > 1 else ""
        with torch.no_grad():
            index_q, groups, ends = self.indexer.project(
                hidden, positions, rotary, packing
            )
            starts = mlops.select_compressed_blocks(
                index_q,
                groups,
                ends,
                positions,
                c.indexer_compress_ratio,
                c.indexer_budget,
                physical_blocks=True,
                context=group,
            )
        if group:
            # Keep the two KV heads compact throughout the gather. Each rank
            # computes just its query rows, including in the reverse block map.
            key, value = [
                gather_rows(t[0], size=size, name=group).unsqueeze(0)
                for t in (key, value)
            ]
        return mlops.selected_block_attention(
            query, key, value, starts, c.indexer_compress_ratio, context=group
        )
