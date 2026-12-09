"""Qwen4 lexical memory, including EOS-aware hashes and packed dilated convolution."""

import math

import mlops
import torch
from torch import nn

from ..moe.initialization import Conv1d, Embedding, Linear
from .hyper_connection import GroupNorm
from .ngram import constants


class NGramEmbedding(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.config = config
        self.layer = layer
        metadata = constants(config, layer)
        for name, values in metadata.items():
            self.register_buffer(name, torch.tensor(values, dtype=torch.long))
        divisor = config.make_ngram_vocab_size_divisible_by
        sizes = metadata["ngram_heads_vocab_sizes"]
        rows = (sum(sizes) + divisor - 1) // divisor * divisor
        self.ngram_embedding = Embedding(
            rows, config.ple_embed_dim // len(sizes), std=config.initializer_range
        )
        self.ngram_embedding.weight.requires_grad_(False)

    def reset_parameters(self):
        for name, values in constants(self.config, self.layer).items():
            storage = getattr(self, name)
            storage.copy_(storage.new_tensor(values))

    def forward(self, tokens, positions):
        ids = mlops.qwen4.ngram_indices(
            tokens,
            positions,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.config.eos_token_id,
        )
        return mlops.embedding(ids, self.ngram_embedding.weight).flatten(-2)


class PerLayerEmbedding(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.config = config
        width = config.hc_count * config.d_model
        self.ple_embedding = NGramEmbedding(config, layer)
        self.key_proj = Linear(
            config.ple_embed_dim, width, std=config.initializer_range
        )
        self.value_proj = Linear(
            config.ple_embed_dim, config.d_model, std=config.initializer_range
        )
        self.norm_key = GroupNorm(config)
        self.norm_query = GroupNorm(config)
        self.norm_conv = GroupNorm(config)
        self.conv1d = Conv1d(
            width, config.ple_conv_kernel_size, std=config.initializer_range
        )

    def forward(self, hidden, tokens, positions):
        c = self.config
        positions = positions.reshape_as(tokens)
        features = self.ple_embedding(tokens, positions)
        group_shape = (c.hc_count, c.d_model)
        gate = mlops.qwen4.normalized_dot(
            self.key_proj(features).unflatten(-1, group_shape),
            hidden.unflatten(-1, group_shape),
            self.norm_key.weight.view(group_shape),
            self.norm_query.weight.view(group_shape),
            c.norm_epsilon,
        ) / math.sqrt(c.d_model)
        gate = gate.sign() * gate.abs().clamp_min(1e-6).sqrt()
        value = (
            gate.sigmoid().unsqueeze(-1) * self.value_proj(features).unsqueeze(-2)
        ).flatten(-2)
        normed = self.norm_conv(value)
        return mlops.qwen4.ple_conv(
            normed, self.conv1d.weight[:, 0], positions, value, c.ngram_size
        )
