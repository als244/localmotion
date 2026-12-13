"""Qwen4 packed text training."""

from dataclasses import replace
from functools import partial

from localmotion_workloads.components import moe_provider
from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.inputs.text import preparation as text

from ..qwen35moe import training as hybrid_moe
from . import config


class Settings(hybrid_moe.Settings):
    family = "qwen4moe"
    catalog = config


def _row_ids(c, layer, arrays):
    import mlops
    import torch

    from localmotion_workloads.models.decoder.packing import packed_metadata

    from .ngram import constants

    tokens = torch.tensor(arrays[text.TOKENS])
    lengths = torch.tensor(arrays[text.LENGTHS])
    positions = packed_metadata(tokens, lengths, capacity=c.max_seq_len).positions
    buffers = constants(c, layer)
    return (
        mlops.qwen4.ngram_indices(
            tokens,
            positions.reshape_as(tokens),
            torch.tensor(buffers["layer_multipliers"]),
            torch.tensor(buffers["ngram_heads_vocab_sizes"]),
            torch.tensor(buffers["ngram_heads_offsets"]),
            c.eos_token_id,
        )
        .numpy()
        .reshape(-1)
    )


def adapter(settings, layout):
    from localmotion.training.components import RowLookup

    c = config.Config(**settings.architecture)
    (tokens,) = layout.local_shape(text.TOKENS)
    return replace(
        text.adapter(settings, layout),
        row_lookups={
            f"blocks.{layer - 1}.ple.ple_embedding.ngram_embedding.weight": RowLookup(
                tokens * (c.ngram_size - 1) * c.heads_per_ngram,
                partial(_row_ids, c, layer - 1),
            )
            for layer in c.ple_layer_ids
        },
    )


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
    ranking = "mlops/compressed-block-topk@4"
    embedding = "mlops/scaled-embedding-gather@1"
    grouped_norm = "mlops/grouped-rmsnorm@1"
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
                    "qwen4_stream_mix_into",
                    "qwen4_stream_mix_bwd",
                    "qwen4_stream_inject",
                    "qwen4_stream_inject_into",
                    "qwen4_stream_inject_bwd",
                    "qwen4_compress_keys",
                    "qwen4_ngram_indices",
                    "qwen4_ple_conv_fwd",
                    "qwen4_ple_conv_bwd",
                )
            },
            "torch.ops.mlops.select_compressed_blocks.default": ranking,
            "torch.ops.mlops.grouped_rms_norm_fwd.default": grouped_norm,
            "torch.ops.mlops.grouped_rms_norm_fwd_into.default": grouped_norm,
            "torch.ops.mlops.grouped_rms_norm_bwd.default": grouped_norm,
            "torch.ops.mlops.selected_block_gqa_fwd.default": attention,
            "torch.ops.mlops.selected_block_gqa_bwd.default": attention,
            "torch.ops.mlops.selected_block_gqa_grouped_bwd.default": (
                "mlops/selected-block-gqa-grouped@2"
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
        input_adapter=adapter,
        configure=Settings.configure,
        gradient_destinations=gradient_rules,
        sources=(
            "models/families/qwen/moe",
            "models/families/qwen/delta_net.py",
            "models/families/qwen/qwen35moe",
            "models/families/qwen/qwen35/checkpoint.py",
        ),
    )
