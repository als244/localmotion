"""Full BF16 fine-tuning of Qwen3.6-35B-A3B on eight GPUs at 128K or 1M context."""

import os
from pathlib import Path

from localmotion_client import Model, Objective, Optimizer, TrainingSetup
from localmotion_client.parallelism import (
    context_parallel,
    data_parallel,
    expert_parallel,
)
from localmotion_client.text import text_build_candidates

VARIANT = os.environ.get("QWEN_VARIANT", "128k")
if VARIANT not in ("128k", "cp8-1m"):
    raise ValueError("QWEN_VARIANT must be 128k or cp8-1m")
OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", f"runs/qwen36-35b-{VARIANT}"))
RANKS = 8
TOKENS = 1_048_576
CP8 = VARIANT == "cp8-1m"
SEQUENCE_LENGTH = TOKENS if CP8 else TOKENS // RANKS
DEVICE_GIB = 75 if CP8 else 40
SPILL_GIB = 112


def workload():
    path = Path(os.environ.get("QWEN_CHECKPOINT", "models/Qwen3.6-35B-A3B"))
    config = {"architecture": {"max_seq_len": SEQUENCE_LENGTH}} if CP8 else None
    return TrainingSetup(
        model=Model.from_pretrained(str(path.expanduser().resolve()), config=config),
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
    if CP8:
        return text_build_candidates(
            microbatch_tokens=[TOKENS],
            max_sequence_length=SEQUENCE_LENGTH,
            max_sequences_per_microbatch=1,
            retention=["cost-attention"],
            parallelism=[context_parallel(data_parallel(RANKS), size=RANKS)],
        )
    return text_build_candidates(
        microbatch_tokens=[SEQUENCE_LENGTH],
        max_sequence_length=SEQUENCE_LENGTH,
        max_sequences_per_microbatch=1,
        retention=["cost-input", "cost-attention"],
        parallelism=[
            data_parallel(RANKS),
            expert_parallel(
                RANKS,
                experts=[
                    "blocks.*.moe.experts.gate_up_weight",
                    "blocks.*.moe.experts.down_weight",
                ],
            ),
        ],
    )
