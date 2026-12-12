"""Fine-tune Qwen4 with LoRA or train its last two blocks."""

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
    # Sequence length, device GiB, spill GiB, MoE chunk size.
    "lora-64k": (65_536, 24, 112, 8192),
    "lora-200k": (204_800, 75, 200, 32_768),
    "lora-256k": (262_144, 75, 256, 32_768),
    "last-two-64k": (65_536, 24, 112, 8192),
    "last-two-128k": (131_072, 24, 112, 8192),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"QWEN_VARIANT must be one of {', '.join(VARIANTS)}")
SEQUENCE_LENGTH, DEVICE_GIB, SPILL_GIB, DEFAULT_MOE_CHUNK = VARIANTS[VARIANT]
LAST_TWO = VARIANT.startswith("last-two-")
OUTPUT = Path(
    os.environ.get(
        "LOCALMOTION_OUTPUT",
        "runs/qwen4" if VARIANT == "lora-64k" else f"runs/qwen4-{VARIANT}",
    )
)
STAGING_BYTES = 1152 << 20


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


def workload():
    if LAST_TWO:
        model = Model.from_pretrained(
            str(CHECKPOINT), trainable=last_two_parameters(final_block=39)
        )
        precision = dict.fromkeys(
            ("gradient_dtype", "master_dtype", "opt_state_dtype"), "float32"
        )
    else:
        model = Model.from_pretrained(str(CHECKPOINT), lora=LoRA(rank=32, alpha=32))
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
        execution=Execution(max_staging_bytes=STAGING_BYTES),
    )
