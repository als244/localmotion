"""Fine-tune Qwen4 with LoRA, its last two blocks or the decoder on eight GPUs."""

import os
from pathlib import Path

from localmotion_client import (
    Execution,
    LoRA,
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
)

CHECKPOINT = (
    Path(os.environ.get("QWEN_CHECKPOINT", "models/Qwen4-35B-A3B"))
    .expanduser()
    .resolve()
)
DATA = Path(os.environ.get("QWEN_DATA", "data/fineweb-qwen4")).expanduser()
VARIANT = os.environ.get("QWEN_VARIANT", "lora-64k")
VARIANTS = {
    # Sequence length, device GiB, spill GiB.
    "decoder-8k": (8192, 24, 112),
    "decoder-128k": (131_072, 24, 112),
    "cp8-1m": (1_048_576, 75, 112),
    "lora-64k": (65_536, 24, 112),
    "lora-200k": (204_800, 75, 200),
    "lora-256k": (262_144, 75, 256),
    "last-two-64k": (65_536, 24, 112),
    "last-two-128k": (131_072, 24, 112),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"QWEN_VARIANT must be one of {', '.join(VARIANTS)}")
SEQUENCE_LENGTH, DEVICE_GIB, SPILL_GIB = VARIANTS[VARIANT]
DECODER_BATCHES = {
    "decoder-8k": 2_097_152,
    "decoder-128k": 1_048_576,
    "cp8-1m": 1_048_576,
}
DECODER = VARIANT in DECODER_BATCHES
TOKENS = DECODER_BATCHES.get(VARIANT, SEQUENCE_LENGTH)
LAST_TWO = VARIANT.startswith("last-two-")
OUTPUT = Path(
    os.environ.get(
        "LOCALMOTION_OUTPUT",
        "runs/qwen4" if VARIANT == "lora-64k" else f"runs/qwen4-{VARIANT}",
    )
)
STAGING_BYTES = 1152 << 20
EXECUTION = Execution(max_staging_bytes=STAGING_BYTES)


def last_two_parameters(final_block):
    """Select the final two blocks with fixed MoE routers and sparse indexers."""
    blocks = (final_block - 1, final_block)
    return (
        *(f"blocks.{i}.*hyper_connection.*" for i in blocks),
        *(f"blocks.{i}.moe.experts.*" for i in blocks),
        *(f"blocks.{i}.moe.shared.*" for i in blocks),
        f"blocks.{final_block - 1}.mixer.*",
        f"blocks.{final_block}.mixer.w*",
        f"blocks.{final_block}.mixer.[qk]_norm.*",
    )


# Train all differentiable decoder paths, including the routers. The discrete
# indexer has no gradient and the mapped Engram table stays frozen on SSD.
DECODER_PARAMETERS = (
    "embed.weight",
    "final_norm.*",
    "lm_head.weight",
    "blocks.*.*hyper_connection.*",
    "blocks.*.moe.*",
    "blocks.*.mixer.w*",
    "blocks.*.mixer.[qk]_norm.*",
    "blocks.*.mixer.A_log",
    "blocks.*.mixer.dt_bias",
    "blocks.*.mixer.conv.*",
    "blocks.*.mixer.lin_norm.*",
    "blocks.*.ple.*_proj.*",
    "blocks.*.ple.norm_*",
    "blocks.*.ple.conv1d.*",
)


def workload():
    if LAST_TWO:
        model = Model.from_pretrained(
            str(CHECKPOINT), trainable=last_two_parameters(final_block=39)
        )
        precision = dict.fromkeys(
            ("gradient_dtype", "master_dtype", "opt_state_dtype"), "float32"
        )
    else:
        model = (
            Model.from_pretrained(str(CHECKPOINT), trainable=DECODER_PARAMETERS)
            if DECODER
            else Model.from_pretrained(str(CHECKPOINT), lora=LoRA(rank=32, alpha=32))
        )
        precision = {
            "gradient_dtype": "bfloat16",
            "master_dtype": "bfloat16",
            "opt_state_dtype": "bfloat16",
            "parameter_rounding": "stochastic",
            "opt_state_rounding": "stochastic",
        }
    return TrainingSetup(
        model=model,
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw", precision=precision),
        execution=EXECUTION,
    )
