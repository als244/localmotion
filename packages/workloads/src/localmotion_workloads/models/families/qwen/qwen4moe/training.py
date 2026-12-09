"""Qwen4 packed text training."""

from dataclasses import replace

from localmotion_workloads.components import moe_provider
from localmotion_workloads.components.decoder import configuration
from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    Settings as DecoderSettings,
)

from . import config


class Settings(DecoderSettings):
    family = "qwen4moe"
    catalog = config
    moe = True
    hybrid = True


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
    ranking = "mlops/compressed-block-topk@1"
    return replace(
        result,
        allocation_invariants={
            **result.allocation_invariants,
            "torch.ops.mlops.select_compressed_blocks.default": ranking,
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
        gradient_destinations=gradient_rules,
        sources=(
            "models/families/qwen/moe",
            "models/families/qwen/delta_net.py",
            "models/families/qwen/qwen35moe",
            "models/families/qwen/qwen35/checkpoint.py",
        ),
    )
