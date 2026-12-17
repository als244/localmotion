"""Qwen model, training objective and optimizer for Build."""

import os
from pathlib import Path

from localmotion_client import (
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)

DEVICE_GIB = 24
SPILL_GIB = 96
OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen30b"))
DATA = Path(os.environ.get("QWEN_DATA", "data/fineweb-qwen3"))

workload = TrainingSetup(
    model=Model(
        "qwen3moe", config={"preset": "30b-a3b"}, initialize=Weights.random(seed=0)
    ),
    objective=Objective.sum(
        {
            "tokens": Objective("cross_entropy"),
            "balance": Objective("moe_balance"),
        },
        weights={"balance": 0.001},
    ),
    optimizer=Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "float32",
            "opt_state_dtype": "float32",
            "master_dtype": "float32",
        },
    ),
)
