"""Exact opaque-call allocation contracts shared by the packed decoder workloads.

These declarations cover fixed geometry/layout and captured scalar arguments,
for every tensor value admitted by the schema. They do not supply byte counts:
the ordinary compiler/profiler and joint admission still own those. The model
source pin includes this file and the MLOps implementation closure; the Program
also pins the Torch toolchain. Unknown implementations remain rejected.

Embedding sorts a fixed number of indices and allocates a full declared table
gradient, regardless of token frequency. RMSNorm allocates an output tensor and
one statistic per row. Its backward allocates one FP32 gain-gradient vector
per row tile. The feature width determines the tile size. SwiGLU and table
RoPE use input-sized outputs and fixed-layout copies. Searchsorted's output and
optional contiguous copies depend only on tensor extents/layout, not boundary values.

Native variable-length attention sizes output/LSE and backward scratch from
total rows, heads, head width, maximum length and the *allocated* sequence slots.
In particular, native FA2 backward uses total_q + 128*slots rows, even when some
slots are empty. FA3 uses shape-bounded scheduler metadata, padded row totals,
splits and semaphores; device-computed scheduling never resizes those buffers.
Hardware/provider qualification is still required for each deployed path.

The FP32 packed attention path can select ATen efficient attention. Its CUDA
forward allocates geometry-sized output/accumulator and aligned row LSE, plus
scalar RNG state. Backward allocates Q/K/V gradients, an aligned optional bias
gradient, row deltas and split-key workspace from tensor geometry, captured
flags and device properties. Mask contents and RNG values do not resize them.
Large-batch chunking likewise uses the batch extent. The Torch toolchain pin
identifies these implementations; other attention entry points need their own
contracts.
"""

CONTRACTS = {
    # LayerNorm writes an input-shaped output and two FP32 scalars per row.
    # Backward uses a contiguous cotangent, input and affine gradients, and
    # two width-sized FP32 partials per group of 64 rows.
    **{
        f"torch.ops.mlops.layer_norm_builtin_triton_{direction}.default": (
            "mlops/layer-norm-fixed-allocation@1"
        )
        for direction in ("fwd", "bwd")
    },
    # The low-rank GEMM adds its result directly to the base projection. Its
    # output and any layout conversion depend only on shape, dtype and strides.
    "torch.ops.mlops.lora_split_projection_add.default": (
        "mlops/lora-split-projection-add@1"
    ),
    "torch.ops.mlops.lora_projection_add.default": "mlops/lora-projection-add@1",
    "torch.ops.mlops.lora_split_projection_add_into.default": (
        "mlops/lora-split-projection-add@1"
    ),
    "torch.ops.mlops.lora_projection_add_into.default": "mlops/lora-projection-add@1",
    # Every supported token objective uses only geometry-sized rowwise tensors.
    # Each projection is consumed once, its requested unit VJPs accumulated,
    # and its logits released before the next chunk. Backward scales saved VJPs.
    "torch.ops.mlops.head_objective_builtin_chunked_fwd.default": (
        "localmotion/token-head-objective-allocation@1"
    ),
    **{
        f"torch.ops.mlops.{name}_{direction}.default": (
            "localmotion/llama-fixed-provider-allocation@1"
        )
        for name in (
            "embedding_builtin_deterministic",
            "rms_norm_builtin_triton",
            "swiglu_builtin_triton",
            "rope_builtin_triton_table",
            "flash_attention_builtin_aten",
        )
        for direction in ("fwd", "bwd")
    },
    "torch.ops.aten.searchsorted.Tensor": "localmotion/aten-searchsorted-allocation@1",
    "torch.ops.aten._scaled_dot_product_efficient_attention.default": (
        "localmotion/aten-efficient-attention-forward-allocation@1"
    ),
    "torch.ops.aten._scaled_dot_product_efficient_attention_backward.default": (
        "localmotion/aten-efficient-attention-backward-allocation@1"
    ),
}
