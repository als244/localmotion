"""Compare token chunk sizes for the selected Qwen4 fine-tuning workload."""

import argparse

from localmotion import build_training, parameter_summary
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import (
    DEFAULT_MOE_CHUNKS,
    DEFAULT_PROJECTION_CHUNKS,
    LAST_TWO,
    OUTPUT,
    SEQUENCE_LENGTH,
    workload,
)


def candidates(
    *, projection_chunks=DEFAULT_PROJECTION_CHUNKS, moe_chunks=DEFAULT_MOE_CHUNKS
):
    boundaries = ["*blocks.1.attn_hyper_connection"]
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
    partition = Policy(
        "localmotion/before_modules@1", {"base": "auto", "patterns": boundaries}
    )
    return text_build_candidates(
        microbatch_tokens=[SEQUENCE_LENGTH],
        max_sequences_per_microbatch=1,
        max_sequence_length=SEQUENCE_LENGTH,
        projection_chunks=projection_chunks,
        moe_chunks=moe_chunks,
        partition=partition,
        retention=["attention-input"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    for name, sizes in (
        ("projection", DEFAULT_PROJECTION_CHUNKS),
        ("moe", DEFAULT_MOE_CHUNKS),
    ):
        parser.add_argument(
            f"--{name}-chunks",
            type=int,
            nargs="+",
            default=sizes,
            metavar="TOKENS",
            help="Chunk sizes to compare. Use 0 for the full sequence.",
        )
    args = parser.parse_args()
    training = workload()
    print(parameter_summary(training), flush=True)
    build_training(
        OUTPUT / "builds.lm", training, build_candidates=candidates(**vars(args))
    )
