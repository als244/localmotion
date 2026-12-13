"""Fixed-geometry partial RoPE, convolution and gated DeltaNet contracts.

Partial RoPE writes input-sized outputs. FLA norm outputs/partials depend on
rows, widths and device geometry. Packed convolution and DeltaNet always receive
fixed-capacity cumulative/chunk tensors: NT is their allocated row count, not
the number of nonempty chunks. Histories, per-chunk weight partials, WY factors
and offsets therefore have fixed extents even for empty slots. MLOps disables
FLA's tensor cache so replay does not retain index allocations.

Registration pins the provider implementation. These contracts cover allocation
behavior; measurement and joint admission still supply sizes and physical placement.
"""

CONTRACT_ID = "localmotion/moe-fixed-provider-allocation@1"

CONTRACTS = {
    **{
        f"torch.ops.mlops.{name}_{direction}.default": CONTRACT_ID
        for name in (
            "partial_rope_builtin_triton",
            "causal_conv_silu_fla",
            "l2_norm_fla",
            "gated_rms_norm_fla",
            "linear_attention_fla_gated_delta_rule",
        )
        for direction in ("fwd", "bwd")
    },
    # Caller-owned results keep the same geometry-dependent scratch and
    # inverse-norm statistic. RoPE reads a fixed number of channels per head.
    "torch.ops.mlops.partial_rope_builtin_triton_fwd_into.default": CONTRACT_ID,
    "torch.ops.mlops.partial_rope_builtin_triton_bwd_into.default": CONTRACT_ID,
    "torch.ops.mlops.l2_norm_fla_fwd_into.default": CONTRACT_ID,
    "torch.ops.mlops.causal_conv_silu_fla_input_bwd.default": CONTRACT_ID,
}
