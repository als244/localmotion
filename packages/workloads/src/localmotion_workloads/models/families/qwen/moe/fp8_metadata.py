"""Checkpoint declarations for Qwen's separately stored block-scaled experts."""


def checkpoint_fp8(metadata, overrides):
    text = metadata.get("text_config", metadata)
    quantization = metadata.get("quantization_config") or text.get(
        "quantization_config"
    )
    if quantization and (
        quantization.get("quant_method") != "fp8"
        or quantization.get("fmt", "e4m3") != "e4m3"
        or quantization.get("weight_block_size") != [128, 128]
        or quantization.get("activation_scheme") != "dynamic"
    ):
        raise ValueError(
            "Qwen FP8 requires dynamic activations and E4M3 128x128 expert scales"
        )
    encoded = bool(quantization)
    if overrides.get("fp8_checkpoint", encoded) != encoded:
        raise ValueError(
            "Qwen storage differs from the checkpoint quantization declaration"
        )
    return encoded


def validate_expert_tensors(tensors, config, prefix, *, scale_dtypes):
    """Return the FP8 payload keys after checking every expert and its block scales."""
    weights = set()
    for layer in range(config.n_layers):
        for expert in range(config.n_experts):
            root = f"{prefix}layers.{layer}.mlp.experts.{expert}."
            for proj in ("gate_proj", "up_proj", "down_proj"):
                rows, cols = config.d_ff_expert, config.d_model
                if proj == "down_proj":
                    rows, cols = cols, rows
                key = root + proj + ".weight"
                value = tensors.get(key, {})
                if value.get("dtype") != "F8_E4M3" or tuple(value.get("shape", ())) != (
                    rows,
                    cols,
                ):
                    raise ValueError(f"expected F8_E4M3 {(rows, cols)} for {key}")
                weights.add(key)
                key += "_scale_inv"
                scale = tensors.get(key, {})
                shape = (-(-rows // 128), -(-cols // 128))
                if (
                    scale.get("dtype") not in scale_dtypes
                    or tuple(scale.get("shape", ())) != shape
                ):
                    raise ValueError(
                        f"expected {' or '.join(scale_dtypes)} {shape} for {key}"
                    )
    return weights
