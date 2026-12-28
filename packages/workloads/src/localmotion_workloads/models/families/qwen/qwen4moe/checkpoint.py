"""Bounded text checkpoint reads, including numeric PLE shard order."""

import torch

from localmotion_workloads.initialization.checkpoint import (
    concatenated,
    layer_name,
    tensor,
)

from ..moe.fp8_checkpoint import scaled_matrices
from ..qwen35moe.checkpoint import Qwen35MoECheckpoint
from .config import from_huggingface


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
        source = self._special_source(name, self.prefix)
        if source is None:
            return super().sources(name, config)
        if (
            name.endswith(".ngram_embedding.weight")
            and source.keys[0] not in self.reader.info
        ):
            table = source.keys[0].removesuffix("weight")
            return concatenated(
                *(f"{table}shard_{i}.weight" for i in range(config.split_ngram_parts))
            )
        return source

    @staticmethod
    def text_source(name, config, root="model."):
        return Qwen4MoECheckpoint._special_source(
            name, root
        ) or Qwen35MoECheckpoint.text_source(name, config, root)

    @staticmethod
    def _special_source(name, root):
        if name.startswith("final_norm."):
            return tensor(
                root + "hyper_connection_mixer." + name.removeprefix("final_norm.")
            )
        block = layer_name(name)
        if block is not None:
            index, rest = block
            prefix = f"{root}layers.{index}."
            if rest.startswith(
                ("ple.", "attn_hyper_connection.", "mlp_hyper_connection.")
            ):
                return tensor(prefix + rest)
            if rest.startswith("mixer.indexer."):
                return tensor(prefix + "self_attn." + rest.removeprefix("mixer."))
        return None
