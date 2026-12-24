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
    # The sparse indexer rotates pooled keys at global physical group starts.
    global_mrope = True


_HISTORY = ("inputs", "context_history")


def _row_ids(c, layer, arrays):
    import mlops
    import torch

    from localmotion_workloads.models.decoder.packing import (
        ContextLengths,
        packed_metadata,
    )

    from .ngram import constants

    tokens = torch.tensor(arrays[text.TOKENS])
    lengths = torch.tensor(arrays[text.LENGTHS])
    history = arrays.get(_HISTORY)
    if history is not None:
        lengths = ContextLengths(lengths, torch.tensor(arrays[text.BOUNDARIES]))
    positions = packed_metadata(tokens, lengths, capacity=c.max_seq_len).positions
    skip = 0
    if history is not None:
        skip = history.shape[1]
        positions = torch.nn.functional.pad(positions, (skip, 0))
        tokens = torch.cat((torch.tensor(history), tokens), 1)
    buffers = constants(c, layer)
    return (
        mlops.qwen4.ngram_indices(
            tokens,
            positions.reshape_as(tokens),
            torch.tensor(buffers["layer_multipliers"]),
            torch.tensor(buffers["ngram_heads_vocab_sizes"]),
            torch.tensor(buffers["ngram_heads_offsets"]),
            c.eos_token_id,
        )[:, skip:]
        .numpy()
        .reshape(-1)
    )


def adapter(settings, layout):
    from localmotion.training.components import RowLookup

    c = config.Config(**settings.architecture)
    (tokens,) = layout.local_shape(text.TOKENS)
    lookups = {
        f"blocks.{layer - 1}.ple.ple_embedding.ngram_embedding.weight": RowLookup(
            tokens * (c.ngram_size - 1) * c.heads_per_ngram,
            partial(_row_ids, c, layer - 1),
            exact=True,
        )
        for layer in c.ple_layer_ids
    }
    base = replace(text.adapter(settings, layout), row_lookups=lookups)
    if layout.placement.context_parallel:
        from localmotion_client.protocol.inputs import TensorField

        width = c.ngram_size - 1

        def fill(context, arrays):
            base.fill(context, arrays)
            # Read the preceding IDs from the CPU pack once. Both the SSD
            # prefetch callback and the device hash receive the same prefix.
            stop = -int(arrays[text.BOUNDARIES][0])
            n = min(stop, width)
            if n:
                arrays[_HISTORY][0, -n:] = context.routed.owner.fields[text.TOKENS][
                    stop - n : stop
                ]

        metadata = (
            *base.metadata,
            TensorField(
                _HISTORY, "int64", (1, width), minimum=0, maximum=c.vocab_size - 1
            ),
        )
        return replace(base, metadata=metadata, fill=fill)
    return base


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
    ranking = "mlops/compressed-block-topk@5"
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
                "mlops/selected-block-gqa-grouped@3"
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
        context_parallel=True,
        configure=Settings.configure,
        gradient_destinations=gradient_rules,
        sources=(
            "models/families/qwen/moe",
            "models/families/qwen/delta_net.py",
            "models/families/qwen/qwen35moe",
            "models/families/qwen/qwen35/checkpoint.py",
        ),
    )
