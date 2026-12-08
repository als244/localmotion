"""Capture four microbatch capacities for Qwen3-30B-A3B on the head-node GPU."""

from settings import PREPARATION, RANKS, workload

from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel, expert_parallel

if __name__ == "__main__":
    build_training(
        PREPARATION / "builds.lm",
        workload(),
        build_candidates=BuildCandidates(
            microbatch_sizes=[8192, 16384, 32768, 65536],
            microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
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
        ),
    )
