"""Inkling setup reuses the packed-text component and standard execution hooks."""

from contextlib import contextmanager
from dataclasses import asdict, replace

from localmotion_workloads.components import training_options
from localmotion_workloads.components.decoder import configuration
from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.moe_allocations import CONTRACTS

from . import config, partition


class Settings(configuration.ImageSettings):
    family = "inkling2_mini"
    catalog = config


def build(settings, context):
    settings = training_options.for_build(settings, context)
    geometry = dict(settings.architecture)
    resolved = config.Config(**geometry).resolve_experts(lora=bool(settings.lora))
    geometry.update(
        expert_storage=resolved.expert_storage, expert_compute=resolved.expert_compute
    )
    if not settings.lora and resolved.expert_storage == "packed":
        raise ValueError(
            "packed Inkling experts are frozen; use dense storage for full training"
        )
    settings = replace(settings, architecture=geometry)
    from localmotion.training.components import ModelBuild

    # Counts select the rows processed by each expert. The packed kernel has one output
    # per assigned row and a tile prefix sized by the number of experts.
    return ModelBuild(
        asdict(settings),
        grad_dtype=settings.grad_dtype,
        allocation_invariants={
            **CONTRACTS,
            "torch.ops.mlops.attention_residual_streams_backward.default": (
                "localmotion/attention-residual-streams-backward-fixed-shapes@1"
            ),
            "torch.ops.mlops.sigmoid_gated_value.default": (
                "localmotion/fixed-sigmoid-gated-value@1"
            ),
            "torch.ops.mlops.residual_tap_mix.default": "localmotion/fixed-tap-mix@1",
            "torch.ops.mlops.normalized_message_gate.default": (
                "localmotion/fixed-normalized-message-gate@1"
            ),
            "torch.ops.mlops.message_gate_backward_rows.default": (
                "localmotion/fixed-message-gate-backward-rows@1"
            ),
            "torch.ops.mlops.dynamic_residual_conv.default": (
                "localmotion/fixed-dynamic-residual-conv@1"
            ),
            "torch.ops.mlops.dynamic_residual_conv_backward.default": (
                "localmotion/fixed-dynamic-residual-conv-backward@1"
            ),
            "torch.ops.mlops.packed_residual_conv.default": (
                "localmotion/fixed-packed-residual-conv@1"
            ),
            "torch.ops.mlops.packed_residual_conv_dx.default": (
                "localmotion/fixed-packed-residual-conv-dx@1"
            ),
            "torch.ops.mlops.routed_softcapped_swiglu_backward.default": (
                "localmotion/fixed-routed-activation-backward@1"
            ),
            "torch.ops.mlops.routed_softcapped_swiglu.default": (
                "localmotion/fixed-routed-activation@1"
            ),
            "torch.ops.mlops.projected_relative_gqa.default": (
                "localmotion/fixed-group-projected-gqa@1"
            ),
            "torch.ops.mlops.projected_relative_gqa_backward.default": (
                "localmotion/fixed-group-projected-gqa-backward@1"
            ),
            "torch.ops.mlops.relative_gqa_fused.default": (
                "localmotion/fixed-relative-fused-attention@1"
            ),
            "torch.ops.mlops.relative_gqa_fused_backward.default": (
                "localmotion/fixed-relative-fused-attention-backward@2"
            ),
            "torch.ops.mlops.relative_gqa_query_blocks.default": (
                "localmotion/fixed-query-block-attention@1"
            ),
            "torch.ops.mlops.relative_gqa_query_blocks_backward.default": (
                "localmotion/fixed-query-block-attention-backward@2"
            ),
            "torch.ops.mlops.l2_clip_scale.default": (
                "localmotion/fixed-l2-clip-scale@1"
            ),
            "torch.ops.mlops.clip_vector_norm.default": (
                "localmotion/fixed-clip-vector-norm@1"
            ),
            "torch.ops.mlops.stable_normalized_sigmoid_topk.default": (
                "localmotion/fixed-router-sort@1"
            ),
            "torch.ops.mlops.rms_gain_cast.default": (
                "localmotion/fixed-rms-gain-cast@1"
            ),
            "torch.ops.mlops.rms_normalize_fp32.default": (
                "localmotion/fixed-rms-shape@1"
            ),
            "torch.ops.mlops.rms_concat.default": "localmotion/fixed-rms-concat@1",
            "torch.ops.mlops.attention_residual_streams.default": (
                "localmotion/attention-residual-streams-fixed-shapes@1"
            ),
            # ATen topk allocates two [tokens, k] outputs; CUDA selection scratch is
            # sized by input geometry, dimension and k, independent of the selected IDs.
            "torch.ops.aten.topk.default": "localmotion/inkling-fixed-topk@1",
            "torch.ops.mlops.groupwise_expert_linear.default": (
                "localmotion/groupwise-expert-allocation@2"
            ),
            "torch.ops.mlops.microscaled_expert_linear.default": (
                "localmotion/microscaled-expert-allocation@1"
            ),
            "torch.ops.mlops.routed_microscaled_expert_linear.default": (
                "localmotion/routed-microscaled-expert-allocation@1"
            ),
            "torch.ops.mlops.routed_microscaled_lora_up.default": (
                "localmotion/routed-microscaled-lora-allocation@1"
            ),
            "torch.ops.mlops.block_scaled_mxfp8_expert_linear.default": (
                "localmotion/microscaled-expert-allocation@1"
            ),
            "torch.ops.mlops.microscaled_expert_dgrad.default": (
                "localmotion/microscaled-expert-dgrad-allocation@2"
            ),
            "torch.ops.aten.sort.stable": "localmotion/fixed-router-sort@1",
        },
    )


@contextmanager
def capture(settings):
    from torch._inductor import config as inductor

    with (
        training_options.capture_context(settings),
        inductor.patch(
            {"emulate_precision_casts": True, "eager_numerics.division_rounding": True}
        ),
    ):
        yield


def gradient_destinations(settings):
    from localmotion_workloads.integrations.mlops import (
        grouped_lora_gradient_destination_rules,
    )

    return grouped_lora_gradient_destination_rules() if settings.lora else ()


def register(registry):
    partition.register(registry)
    register_decoder(
        registry,
        Settings,
        context_parallel=True,
        build=build,
        capture_context=capture,
        gradient_destinations=gradient_destinations,
        sources=(
            "components/moe_allocations.py",
            "components/hybrid_allocations.py",
            "integrations/mlops.py",
        ),
    )
