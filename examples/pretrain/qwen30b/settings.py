"""Workload shared by the build and profiling jobs."""

from localmotion_client import (
    BatchConfig,
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)
from localmotion_client.parallelism import data_parallel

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
            "parameter_rounding": "stochastic",
            "opt_state_rounding": "stochastic",
        },
    ),
    parallelism=data_parallel(8),
    global_batch=BatchConfig(
        limits={
            "token_capacity": 2097152,
            "max_sequence_length": 4096,
            "max_sequences": 4096,
        }
    ),
)
