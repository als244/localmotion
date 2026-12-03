"""Qwen3-30B-A3B pretraining workload and example output directories."""

import os
from pathlib import Path

from localmotion_client import (
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)

ARTIFACTS = Path(__file__).resolve().parent / os.environ.get(
    "QWEN_RUN_DIR", "artifacts"
)
PREPARATION = ARTIFACTS / "preperation"
EXECUTION = ARTIFACTS / "execution"

RANKS = 16


def workload():
    """Declare the model, objective and optimizer for Build."""
    return TrainingSetup(
        model=Model(
            "qwen3moe",
            config={"preset": "30b-a3b"},
            initialize=Weights.random(seed=0),
        ),
        objective=Objective.sum(
            {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")},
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
