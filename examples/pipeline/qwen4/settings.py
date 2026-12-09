"""Qwen4-35B-A3B LoRA training on one 64K-token sequence per update."""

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
OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen4"))
SEQUENCE_LENGTH = 65536
STAGING_BYTES = 1152 << 20


def workload():
    return TrainingSetup(
        model=Model.from_pretrained(str(CHECKPOINT), lora=LoRA(rank=32, alpha=32)),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "bfloat16",
                "master_dtype": "bfloat16",
                "opt_state_dtype": "bfloat16",
                "parameter_rounding": "stochastic",
                "opt_state_rounding": "stochastic",
            },
        ),
        execution=Execution(max_staging_bytes=STAGING_BYTES),
    )
