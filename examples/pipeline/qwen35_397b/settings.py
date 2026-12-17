"""Checkpoint, optimizer and batch geometry for Qwen3.5-397B-A17B."""

import os
from dataclasses import replace
from pathlib import Path

from localmotion_client import Model, Objective, Optimizer, TrainingSetup
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.text import text_build_candidates

OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/qwen35-397b"))
NODES = 4
GPUS_PER_NODE = 8
RANKS = NODES * GPUS_PER_NODE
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
    dp = data_parallel(RANKS, min_shard_bytes=0)
    ep = expert_parallel(
        RANKS,
        ranks_per_expert_group=GPUS_PER_NODE,
        experts=[
            "blocks.*.moe.experts.gate_up_weight",
            "blocks.*.moe.experts.down_weight",
        ],
        min_shard_bytes=0,
    )
    # Keep EP computation local. The four owners of each expert slice
    # already shard gradients and AdamW state. Shard weights there too.
    ep = replace(
        ep,
        default_parameter_storage=dp.default_parameter_storage,
        parameter_storage={
            name: replace(storage, compute_weights="sharded")
            for name, storage in ep.parameter_storage.items()
        },
    )
    return text_build_candidates(
        microbatch_tokens=[8192, 16384, 32768, 65536],
        max_sequences_per_microbatch=SEQUENCES_PER_RANK,
        max_sequence_length=SEQUENCE_LENGTH,
        retention=["cost-input"],
        parallelism=[dp, ep],
    )
