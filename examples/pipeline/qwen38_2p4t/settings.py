"""Qwen3.8-2.4T-A95B-FP8 LoRA with one 32K sequence per rank."""

import os
from pathlib import Path

from examples.pipeline._qwen_moe import RANKS, layouts
from localmotion_client import LoRA, Model, Objective, Optimizer, TrainingSetup
from localmotion_client.text import text_build_candidates

OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen38-2p4t-fp8-lora"))
SEQUENCE_LENGTH = 32_768
TOKENS = SEQUENCE_LENGTH * RANKS
DEVICE_GIB = 75
SPILL_GIB = 112


def workload():
    path = Path(os.environ.get("QWEN_CHECKPOINT", "models/Qwen3.8-2.4T-A95B-FP8"))
    return TrainingSetup(
        model=Model.from_pretrained(
            str(path.expanduser().resolve()), lora=LoRA(rank=32, alpha=32)
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "float32",
                "master_dtype": "float32",
                "opt_state_dtype": "float32",
            },
        ),
    )


def candidates():
    return text_build_candidates(
        microbatch_tokens=[SEQUENCE_LENGTH],
        max_sequences_per_microbatch=1,
        max_sequence_length=SEQUENCE_LENGTH,
        retention=["cost-input"],
        parallelism=layouts(routed_lora=True),
    )
