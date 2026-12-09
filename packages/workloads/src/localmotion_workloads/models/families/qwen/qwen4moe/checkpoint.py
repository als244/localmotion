"""Bounded text checkpoint reads, including numeric PLE shard order."""

from localmotion_workloads.initialization.checkpoint import (
    concatenated,
    layer_name,
    tensor,
)

from ..qwen35moe.checkpoint import Qwen35MoECheckpoint
from .config import from_huggingface


class Qwen4MoECheckpoint(Qwen35MoECheckpoint):
    config_from_metadata = staticmethod(from_huggingface)
    checkpoint_buffers = frozenset(
        ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    )

    def __init__(self, directory, **overrides):
        super().__init__(directory, **overrides)
        if "model.embed_tokens.weight" in self.reader.info:
            self.prefix = "model."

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
