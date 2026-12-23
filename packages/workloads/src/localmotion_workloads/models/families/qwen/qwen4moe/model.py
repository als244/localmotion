"""Qwen4 MoE text decoder with persistent gated residual streams."""

import torch
from torch import nn

from ..moe.attention import GatedDeltaNet
from ..moe.experts import MoE
from ..moe.model import QwenMoE
from .attention import SparseAttention
from .config import Config
from .hyper_connection import HyperConnection, inject
from .ple import PerLayerEmbedding


class Block(nn.Module):
    def __init__(self, config, index, expert_factory):
        super().__init__()
        self.kind = config.layer_kind(index)
        self.ple = (
            PerLayerEmbedding(config, index)
            if index + 1 in config.ple_layer_ids
            else None
        )
        self.attn_hyper_connection = HyperConnection(config)
        self.mlp_hyper_connection = HyperConnection(config)
        if self.kind == "linear":
            self.mixer = GatedDeltaNet(config)
            self.mixer.lin_norm.activation = config.output_gate_type
        else:
            self.mixer = SparseAttention(config)
        self.moe = MoE(config, index, expert_factory=expert_factory)

    def forward(
        self, hidden, packing, rotary, cumulative, chunks, *, tokens, router_mask=None
    ):
        if self.ple is not None:
            hidden = hidden + self.ple(
                hidden, tokens, packing.positions, context=packing
            )
        mixed, weights = self.attn_hyper_connection(hidden)
        update = (
            self.mixer(mixed, packing, rotary)
            if self.kind == "full"
            else self.mixer(
                mixed,
                cumulative,
                chunks,
                context_size=packing.context_size,
                context_rank=packing.context_rank,
            )
        )
        hidden = inject(hidden, update, weights)
        mixed, weights = self.mlp_hyper_connection(hidden)
        update, counts, probabilities = self.moe(
            mixed, torch.zeros_like(mixed), router_mask=router_mask
        )
        return inject(hidden, update, weights), counts, probabilities


class Model(QwenMoE):
    block_class = Block

    def __init__(self, config=None, **options):
        super().__init__(config or Config(), **options)

    @property
    def mapped_parameters(self):
        # Trainability is resolved after construction, before Build.
        placements = {}
        for i in self.config.ple_layer_ids:
            name = f"blocks.{i - 1}.ple.ple_embedding.ngram_embedding.weight"
            placements[name] = (
                "host" if self.get_parameter(name).requires_grad else "ssd"
            )
        return placements

    @staticmethod
    def output_mixer(config):
        return HyperConnection(config, inject=False)

    def embed_tokens(self, tokens, **images):
        embedded = super().embed_tokens(tokens, **images)
        return torch.cat((embedded,) * self.config.hc_count, dim=-1)
