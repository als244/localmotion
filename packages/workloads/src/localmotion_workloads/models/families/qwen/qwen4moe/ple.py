"""Qwen4 lexical memory, including EOS-aware hashes and packed dilated convolution."""

import math

import mlops
import torch
from mlops.context_parallel import preceding_rows
from torch import nn
from torch.nn import functional as F

from ..moe.initialization import Conv1d, Embedding, Linear
from .hyper_connection import GroupNorm
from .ngram import constants


class ScaledEmbedding(nn.Module):
    def __init__(self, rows, width):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros((rows, width), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.bfloat16))

    def reset_parameters(self):
        self.weight_scale.fill_(1)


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
        width = config.ple_embed_dim // len(sizes)
        name = f"blocks.{layer}.ple.ple_embedding.ngram_embedding.weight"
        self.ngram_embedding = (
            ScaledEmbedding(rows, width)
            if config.fp8_checkpoint and name not in config.bf16_from_fp8
            else Embedding(rows, width, std=config.initializer_range)
        )
        self.ngram_embedding.weight.requires_grad_(False)

    def reset_parameters(self):
        for name, values in constants(self.config, self.layer).items():
            storage = getattr(self, name)
            storage.copy_(storage.new_tensor(values))

    def forward(self, tokens, positions, history=None):
        if history is not None:
            tokens = torch.cat((history, tokens), dim=1)
            positions = F.pad(positions, (history.shape[1], 0))
        ids = mlops.qwen4.ngram_indices(
            tokens,
            positions,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.config.eos_token_id,
        )
        if history is not None:
            ids = ids[:, history.shape[1] :].contiguous()
        table = self.ngram_embedding
        if isinstance(table, ScaledEmbedding):
            return mlops.scaled_fp8_embedding(
                ids, table.weight, table.weight_scale
            ).flatten(-2)
        return mlops.embedding(ids, table.weight).flatten(-2)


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

    def forward(self, hidden, tokens, positions, *, context=None):
        c = self.config
        positions = positions.reshape_as(tokens)
        size = 1 if context is None else context.context_size
        history = None
        if size > 1:
            history = context.history
            if history is None:
                # Direct module calls have no CPU input adapter.
                history = preceding_rows(
                    tokens[0],
                    context.context_rank,
                    c.ngram_size - 1,
                    size=size,
                    name="context",
                ).unsqueeze(0)
        features = self.ple_embedding(tokens, positions, history)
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
        prior = (c.ple_conv_kernel_size - 1) * c.ngram_size if size > 1 else 0
        if prior:
            prefix = preceding_rows(
                normed[0], context.context_rank, prior, size=size, name="context"
            )
            normed = torch.cat((prefix.unsqueeze(0), normed), dim=1)
            positions = F.pad(positions, (prior, 0))
            value = F.pad(value, (0, 0, prior, 0))
        output = mlops.qwen4.ple_conv(
            normed, self.conv1d.weight[:, 0], positions, value, c.ngram_size
        )
        return output[:, prior:] if prior else output
