"""Compare installed Build policies on Qwen3-30B-A3B at 128K packed tokens."""

import argparse
from pathlib import Path

from localmotion import build_training
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates


def stage_partitions():
    return BuildCandidates(
        microbatch_sizes=[131072],
        partitioning=[
            Policy("localmotion/partition@1", {"mode": "auto"}),
            Policy("localmotion/partition@1", {"mode": "whole"}),
        ],
    )


def projection_chunks():
    return text_build_candidates(
        microbatch_tokens=[131072],
        projection_chunks=[0, 8192],
    )


def graph_pair_policies():
    return text_build_candidates(
        microbatch_tokens=[131072],
        retention=["cost-input", "cost-attention", "attention-input"],
    )


def main():
    comparisons = {
        "partitioning": stage_partitions,
        "chunking": projection_chunks,
        "retention": graph_pair_policies,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", choices=comparisons)
    parser.add_argument("--output", type=Path, help="Override the build artifact path")
    args = parser.parse_args()

    workload = TrainingSetup(
        model=Model(
            "qwen3moe",
            config={"preset": "30b-a3b"},
            initialize=Weights.random(seed=0),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 131072,
                "max_sequence_length": 32768,
                "max_sequences": 4,
            }
        ),
    )
    output = args.output or Path(args.comparison) / "build.lm"
    build_training(output, workload, build_candidates=comparisons[args.comparison]())


if __name__ == "__main__":
    main()
