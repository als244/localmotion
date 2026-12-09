"""Compare full-length execution with 8K projections and configurable MoE chunks."""

import argparse

from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import OUTPUT, SEQUENCE_LENGTH, workload

partition = Policy(
    "localmotion/before_modules@1",
    {"base": "auto", "patterns": ["*blocks.1.attn_hyper_connection"]},
)


def candidates(moe_chunks):
    chunk_pairs = [(0, 0)] + [(8192, size) for size in moe_chunks]
    cases = [
        text_build_candidates(
            microbatch_tokens=[SEQUENCE_LENGTH],
            max_sequences_per_microbatch=1,
            max_sequence_length=SEQUENCE_LENGTH,
            projection_chunks=[projection],
            moe_chunks=[expert],
            partition=partition,
            retention=["attention-input"],
        ).cases[0]
        for projection, expert in chunk_pairs
    ]
    return BuildCandidates(
        cases=cases,
        microbatch_limits={"max_sequence_length": SEQUENCE_LENGTH, "max_sequences": 1},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--moe-chunks",
        type=int,
        nargs="+",
        default=[8192],
        metavar="TOKENS",
        help="Expert chunk sizes to try with 8K projections (default: 8192)",
    )
    args = parser.parse_args()
    build_training(
        OUTPUT / "builds.lm", workload(), build_candidates=candidates(args.moe_chunks)
    )
