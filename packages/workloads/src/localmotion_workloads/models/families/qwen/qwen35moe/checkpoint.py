"""Qwen 3.5 MoE weights from a Hugging Face checkpoint.

The query/gate projection keeps Hugging Face's per-head interleaving, as
the MoE attention implementation expects. Other attention and linear-attention
parameters load as the dense Qwen 3.5 family's do. Floating checkpoints store
fused gate/up and down banks. Block-FP8 checkpoints store one gate, up and down
matrix per expert with separate scales. Both layouts load into the same banks.
The router is ``mlp.gate``; the shared expert's gate and up projections join as its
``gate_up``, its down projection and its own gate load as they are. The
vision tower and the multi-token-prediction head are ignored.
"""

from __future__ import annotations

from localmotion_workloads.initialization.checkpoint import (
    Checkpoint,
    Source,
    concatenated,
    layer_name,
    tensor,
)
from localmotion_workloads.models.families.qwen.qwen35.checkpoint import (
    PREFIX,
    block_source,
)

from .config import from_huggingface

MIXTURE = {
    "moe.router.weight": "mlp.gate.weight",
    "moe.experts.gate_up_weight": "mlp.experts.gate_up_proj",
    "moe.experts.down_weight": "mlp.experts.down_proj",
    "moe.shared.down.weight": "mlp.shared_expert.down_proj.weight",
    "moe.shared.gate.weight": "mlp.shared_expert_gate.weight",
}


class Qwen35MoECheckpoint(Checkpoint):
    prefix = PREFIX
    config_from_metadata = staticmethod(from_huggingface)
    ignored_prefixes = ("model.visual.", "mtp.")

    def __init__(self, directory, **overrides):
        super().__init__(directory, **overrides)
        if "model.embed_tokens.weight" in self.reader.info:
            self.prefix = "model."
        self._expert_sources = {}

    def sources(self, name: str, config) -> Source:
        block = layer_name(name)
        if config.fp8_checkpoint and block is not None:
            layer, rest = block
            prefix = f"{self.prefix}layers.{layer}."
            if rest.startswith("moe.experts."):
                from ..moe.fp8_checkpoint import experts

                if name not in self._expert_sources:
                    self._expert_sources[name] = experts(
                        self.reader, prefix, rest, config
                    )
                return self._expert_sources[name]
        return self.text_source(name, config, self.prefix)

    @staticmethod
    def text_source(name, config, root="model.") -> Source:
        if name.startswith("visual."):
            return tensor("model." + name)
        if name == "embed.weight":
            return tensor(root + "embed_tokens.weight")
        if name == "final_norm.weight":
            return tensor(root + "norm.weight")
        if name == "lm_head.weight":
            return tensor("lm_head.weight")
        block = layer_name(name)
        if block is not None:
            layer, rest = block
            prefix = f"{root}layers.{layer}."
            if rest == "mixer.wq.weight" and config.layer_kind(layer) == "full":
                return tensor(prefix + "self_attn.q_proj.weight")
            if rest in MIXTURE:
                return tensor(prefix + MIXTURE[rest])
            if rest == "moe.shared.gate_up.weight":
                return concatenated(
                    prefix + "mlp.shared_expert.gate_proj.weight",
                    prefix + "mlp.shared_expert.up_proj.weight",
                )
            source = block_source(prefix, rest, config, config.layer_kind(layer))
            if source is not None:
                return source
        raise ValueError(f"no checkpoint source for {name}")


__all__ = ["Qwen35MoECheckpoint"]
