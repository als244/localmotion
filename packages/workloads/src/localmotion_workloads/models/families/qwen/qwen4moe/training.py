"""Qwen4 packed text training."""

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase

from localmotion_workloads.components import moe_provider, training_options
from localmotion_workloads.components.decoder import configuration
from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    Settings as DecoderSettings,
)

from . import config


@dataclass(frozen=True)
class Settings(DecoderSettings):
    trainable_compute_weights: str = "bfloat16"
    family = "qwen4moe"
    catalog = config
    moe = True
    hybrid = True
    expert_lora = True

    @property
    def native_expert_banks(self):
        if not self.architecture["fp8_checkpoint"]:
            return ()
        return tuple(
            name
            for layer in range(self.architecture["n_layers"])
            for bank in ("gate_up_weight", "down_weight")
            if (name := f"blocks.{layer}.moe.experts.{bank}")
            not in self.architecture["bf16_from_fp8"]
        )

    block_activation_group_size = 128


def configure(model):
    values = training_options.configure(model, label=Settings.family)
    policy = values.get("trainable_compute_weights", "bfloat16")
    if policy not in ("bfloat16", "checkpoint"):
        raise ValueError("trainable_compute_weights must be bfloat16 or checkpoint")
    architecture = values.get("architecture", {})
    if not architecture.get("fp8_checkpoint"):
        return values
    preset = values.get("preset", "tiny")
    if preset not in config.PRESETS:
        raise ValueError(f"unknown {Settings.family} preset: {preset}")
    c = replace(config.PRESETS[preset], **architecture)
    converted = []
    for layer in range(c.n_layers):
        root = f"blocks.{layer}."
        names = [
            root + "moe.experts." + bank for bank in ("gate_up_weight", "down_weight")
        ]
        if layer + 1 in c.ple_layer_ids:
            names.append(root + "ple.ple_embedding.ngram_embedding.weight")
        for name in names:
            selected = (
                model.lora is None and ".experts." in name
                if model.trainable is None
                else any(fnmatchcase(name, pattern) for pattern in model.trainable)
            )
            if selected and (policy == "bfloat16" or ".ngram_embedding." in name):
                if policy == "checkpoint":
                    raise ValueError(
                        "training the per-tensor-scaled Engram table "
                        "requires bfloat16 compute weights"
                    )
                converted.append(name)
    values["architecture"] = {**architecture, "bf16_from_fp8": tuple(converted)}
    return values


def gradient_rules(settings):
    from localmotion.pytorch import GradientDestinationRule

    return (
        *moe_provider.gradient_destination_rules(settings),
        GradientDestinationRule(
            "mlops.embedding_builtin_deterministic_bwd.default",
            "mlops.embedding_builtin_deterministic_bwd_accumulate.default",
            output_indices=(0,),
            version=1,
            supports_row_sparse=True,
        ),
    )


def build(settings, context):
    result = configuration.build(settings, context)
    # Query tiles, candidate blocks and grouped KV gradients use shape-bounded
    # scratch. Packed positions only select which rows enter each tile.
    attention = "mlops/selected-block-gqa@1"
    ranking = "mlops/compressed-block-topk@3"
    layouts = list(result.component_layouts)
    if settings.native_expert_banks:
        from localmotion.training.components import ComponentLayout

        c = config.Config(**settings.architecture)
        for layer in range(c.n_layers):
            for bank in ("gate_up_weight", "down_weight"):
                name = f"blocks.{layer}.moe.experts.{bank}"
                if name not in c.bf16_from_fp8:
                    layouts.extend(
                        (
                            ComponentLayout(
                                name, ("_data",), (0, 1, 2), "mlops/block-fp8@1"
                            ),
                            ComponentLayout(
                                name,
                                ("_scale",),
                                (0, 1, 2),
                                "mlops/block-fp8@1",
                                blocks=(1, 128, 128),
                            ),
                        )
                    )
    return replace(
        result,
        component_layouts=tuple(layouts),
        allocation_invariants={
            **result.allocation_invariants,
            **{
                f"torch.ops.mlops.{operator}.default": f"mlops/{contract}@1"
                for operator, contract in (
                    ("scaled_fp8_embedding", "scaled-embedding-gather"),
                    ("block_fp8_grouped_projection", "block-fp8-grouped-projection"),
                    ("requantize_block_fp8", "block-fp8-encoding"),
                )
            },
            **{
                f"torch.ops.mlops.{operator}.default": "mlops/qwen4-packed-text@1"
                for operator in (
                    "qwen4_normalized_dot",
                    "qwen4_normalized_dot_bwd",
                    "qwen4_stream_mix",
                    "qwen4_stream_mix_bwd",
                    "qwen4_stream_inject",
                    "qwen4_stream_inject_bwd",
                    "qwen4_compress_keys",
                    "qwen4_ngram_indices",
                    "qwen4_ple_conv_fwd",
                    "qwen4_ple_conv_bwd",
                )
            },
            "torch.ops.mlops.select_compressed_blocks.default": ranking,
            "torch.ops.mlops.grouped_rms_norm_fwd.default": "mlops/grouped-rmsnorm@1",
            "torch.ops.mlops.grouped_rms_norm_bwd.default": "mlops/grouped-rmsnorm@1",
            "torch.ops.mlops.selected_block_gqa_fwd.default": attention,
            "torch.ops.mlops.selected_block_gqa_bwd.default": attention,
            (
                "torch.ops.mlops.embedding_builtin_deterministic_bwd_accumulate.default"
            ): "mlops/embedding-segmented-accumulation@1",
        },
    )


def register(registry):
    register_decoder(
        registry,
        Settings,
        build=build,
        configure=configure,
        gradient_destinations=gradient_rules,
        sources=(
            "models/families/qwen/moe",
            "models/families/qwen/delta_net.py",
            "models/families/qwen/qwen35moe",
            "models/families/qwen/qwen35/checkpoint.py",
        ),
    )
