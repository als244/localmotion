"""Qwen4 lexical memory, including EOS-aware hashes and packed dilated convolution."""

import math

import mlops
import torch
from torch import nn
from torch.nn import functional as F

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
        c = self.config
        tokens = tokens.long()
        mixed = tokens * self.layer_multipliers[0]
        valid = torch.ones_like(tokens, dtype=torch.bool)
        indices = []
        for distance in range(1, c.ngram_size):
            shifted = F.pad(tokens, (distance, 0), value=c.eos_token_id)[
                :, : tokens.shape[1]
            ]
            valid = valid & (positions >= distance) & (shifted != c.eos_token_id)
            previous = torch.where(valid, shifted, c.eos_token_id)
            mixed = torch.bitwise_xor(
                mixed, previous * self.layer_multipliers[distance]
            )
            heads = slice(
                (distance - 1) * c.heads_per_ngram, distance * c.heads_per_ngram
            )
            indices.append(
                mixed.unsqueeze(-1) % self.ngram_heads_vocab_sizes[heads].clamp_min(1)
                + self.ngram_heads_offsets[heads]
            )
        ids = torch.cat(indices, dim=-1)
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
        gate = (
            self.norm_key(self.key_proj(features)) * self.norm_query(hidden)
        ).unflatten(-1, (c.hc_count, c.d_model)).sum(-1) / math.sqrt(c.d_model)
        gate = gate.sign() * gate.abs().clamp_min(1e-6).sqrt()
        value = (
            gate.sigmoid().unsqueeze(-1) * self.value_proj(features).unsqueeze(-2)
        ).flatten(-2)
        normed = self.norm_conv(value)
        weight = self.conv1d.weight[:, 0]
        convolution = normed.float() * weight[:, -1].float()
        for lag in range(1, c.ple_conv_kernel_size):
            distance = lag * c.ngram_size
            earlier = F.pad(normed, (0, 0, distance, 0))[:, : tokens.shape[1]]
            earlier = earlier * (positions >= distance).unsqueeze(-1)
            convolution = convolution + earlier.float() * weight[:, -lag - 1].float()
        return value + F.silu(convolution.to(value.dtype))
