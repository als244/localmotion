"""Bounded text checkpoint reads, including numeric PLE shard order."""

from dataclasses import replace

import torch

from localmotion_workloads.initialization.checkpoint import (
    concatenated,
    layer_name,
    tensor,
)

from ..qwen35moe.checkpoint import Qwen35MoECheckpoint
from .config import from_huggingface
from .fp8_checkpoint import experts, scaled_matrices


class Qwen4MoECheckpoint(Qwen35MoECheckpoint):
    config_from_metadata = staticmethod(from_huggingface)
    checkpoint_buffers = frozenset(
        (
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
            "weight_scale",
        )
    )

    def __init__(self, directory, **overrides):
        super().__init__(directory, **overrides)
        self._sources = {}
        if "model.embed_tokens.weight" in self.reader.info:
            self.prefix = "model."

    def _source_for_destination(self, name, dtype):
        key = (name, dtype)
        if key not in self._sources:
            result = self.sources(name, self.config)
            if (
                self.config.fp8_checkpoint
                and name.endswith(".ngram_embedding.weight")
                and dtype != torch.float8_e4m3fn
            ):
                scale = result.keys[0].rsplit("shard_", 1)[0] + "weight_scale"
                result = scaled_matrices(
                    self.reader,
                    [(k, scale) for k in result.keys],
                    result.geometry(self.reader),
                    scalar=True,
                )
            self._sources[key] = result
        return self._sources[key]

    def sources(self, name, config):
        final = "final_norm."
        if name.startswith(final):
            return tensor(
                self.prefix + "hyper_connection_mixer." + name.removeprefix(final)
            )
        block = layer_name(name)
        if block is not None:
            index, rest = block
            prefix = f"{self.prefix}layers.{index}."
            if config.fp8_checkpoint and rest.startswith("moe.experts."):
                source = experts(self.reader, prefix, rest, config)
                return replace(source, shape=source.geometry(self.reader))
            if rest == "ple.ple_embedding.ngram_embedding.weight":
                table = prefix + rest.removesuffix("weight")
                if table + "weight" in self.reader.info:
                    return tensor(table + "weight")
                return concatenated(
                    *(
                        f"{table}shard_{i}.weight"
                        for i in range(config.split_ngram_parts)
                    )
                )
            if rest.startswith(
                ("ple.", "attn_hyper_connection.", "mlp_hyper_connection.")
            ):
                return tensor(prefix + rest)
            if rest.startswith("mixer.indexer."):
                return tensor(prefix + "self_attn." + rest.removeprefix("mixer."))
        return super().sources(name, config)
