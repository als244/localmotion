"""Qwen4 packed text training."""

from dataclasses import replace

from localmotion_workloads.components import moe_provider
from localmotion_workloads.components.decoder import register as register_decoder

from ..qwen35moe import training as hybrid_moe
from . import config


class Settings(hybrid_moe.Settings):
    family = "qwen4moe"
    catalog = config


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
    result = hybrid_moe.build(settings, context)
    # Query tiles, candidate blocks and grouped KV gradients use shape-bounded
    # scratch. Packed positions only select which rows enter each tile.
    attention = "mlops/selected-block-gqa@1"
    ranking = "mlops/compressed-block-topk@3"
    embedding = "mlops/scaled-embedding-gather@1"
    return replace(
        result,
        allocation_invariants={
            **result.allocation_invariants,
            "torch.ops.mlops.scaled_fp8_embedding.default": embedding,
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
            "torch.ops.mlops.selected_block_gqa_grouped_bwd.default": (
                "mlops/selected-block-gqa-grouped@1"
            ),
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
        configure=Settings.configure,
        gradient_destinations=gradient_rules,
        sources=(
            "models/families/qwen/moe",
            "models/families/qwen/delta_net.py",
            "models/families/qwen/qwen35moe",
            "models/families/qwen/qwen35/checkpoint.py",
        ),
    )
