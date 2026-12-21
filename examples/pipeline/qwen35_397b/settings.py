"""Checkpoint, optimizer and batch geometry for Qwen3.5-397B-A17B."""

import os
from pathlib import Path

from examples.pipeline._qwen_moe import RANKS, layouts
from localmotion_client import Model, Objective, Optimizer, TrainingSetup
from localmotion_client.text import text_build_candidates

OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen35-397b"))
SEQUENCE_LENGTH = 8192
SEQUENCES_PER_RANK = 8
TOKENS = SEQUENCE_LENGTH * SEQUENCES_PER_RANK * RANKS
DEVICE_GIB = 75
SPILL_GIB = 112


def workload():
    path = Path(os.environ.get("QWEN_CHECKPOINT", "models/Qwen3.5-397B-A17B"))
    return TrainingSetup(
        model=Model.from_pretrained(str(path.expanduser().resolve())),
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
    )


def candidates():
    return text_build_candidates(
        microbatch_tokens=[8192, 16384, 32768, 65536],
        max_sequences_per_microbatch=SEQUENCES_PER_RANK,
        max_sequence_length=SEQUENCE_LENGTH,
        retention=["cost-input"],
        parallelism=layouts(),
    )
