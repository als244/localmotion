"""Qwen model, training objective and optimizer for Build."""

from localmotion_client import (
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)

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
