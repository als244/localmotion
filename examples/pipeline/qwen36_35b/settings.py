"""Full BF16 fine-tuning of Qwen3.6-35B-A3B with one 128K sequence per GPU."""

import os
from pathlib import Path

from localmotion_client import Model, Objective, Optimizer, TrainingSetup
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.text import text_build_candidates

OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen36-35b-128k"))
RANKS = 8
SEQUENCE_LENGTH = 131_072
TOKENS = SEQUENCE_LENGTH * RANKS
DEVICE_GIB = 75
SPILL_GIB = 112


def workload():
    path = Path(os.environ.get("QWEN_CHECKPOINT", "models/Qwen3.6-35B-A3B"))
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
        microbatch_tokens=[SEQUENCE_LENGTH],
        max_sequence_length=SEQUENCE_LENGTH,
        max_sequences_per_microbatch=1,
        projection_chunks=[8192],
        moe_chunks=[32768],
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
