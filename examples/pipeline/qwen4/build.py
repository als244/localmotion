"""Compare token chunk sizes for the selected Qwen4 fine-tuning workload."""

import argparse

from localmotion import build_training, parameter_summary
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import DEFAULT_MOE_CHUNK, LAST_TWO, OUTPUT, SEQUENCE_LENGTH, workload


def candidates(moe_chunks):
    boundaries = ["*blocks.1.attn_hyper_connection"]
    chunk_pairs = [(8192, size) for size in moe_chunks]
    if LAST_TWO:
        boundaries.extend(
            (
                "*blocks.*.mixer",
                "*blocks.*.mlp_hyper_connection",
                "*blocks.38.mixer.lin_norm",
                "*blocks.3[89].moe",
                "*blocks.39.attn_hyper_connection",
                "*blocks.3[89].moe.shared",
            )
        )
        chunk_pairs.append((1024, 1024))
    if SEQUENCE_LENGTH == 65536:
        chunk_pairs.insert(0, (0, 0))
    partition = Policy(
        "localmotion/before_modules@1", {"base": "auto", "patterns": boundaries}
    )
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
        default=[DEFAULT_MOE_CHUNK],
        metavar="TOKENS",
        help=f"MoE chunk sizes with 8K projections (default: {DEFAULT_MOE_CHUNK})",
    )
    args = parser.parse_args()
    training = workload()
    print(parameter_summary(training), flush=True)
    build_training(
        OUTPUT / "builds.lm", training, build_candidates=candidates(args.moe_chunks)
    )
