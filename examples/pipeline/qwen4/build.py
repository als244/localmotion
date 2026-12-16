"""Compare chunk sizes and activation retention for Qwen4 fine-tuning."""

import argparse

from localmotion import build_training, parameter_summary
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import LAST_TWO, OUTPUT, SEQUENCE_LENGTH, workload

RETENTION_POLICIES = ("attention-input", "cost-input", "cost-attention")

# Four candidates for every variant. Zero keeps the full sequence.
DEFAULT_PROJECTION_CHUNKS = (0, 8192)
DEFAULT_MOE_CHUNKS = (32_768,)
DEFAULT_RETENTION = ("cost-input", "cost-attention")


def candidates(
    *,
    projection_chunks=DEFAULT_PROJECTION_CHUNKS,
    moe_chunks=DEFAULT_MOE_CHUNKS,
    retention=DEFAULT_RETENTION,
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
        retention=retention,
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
    parser.add_argument(
        "--retention",
        nargs="+",
        choices=RETENTION_POLICIES,
        default=DEFAULT_RETENTION,
        help="Activation retention policies to compare for each pair of chunk sizes.",
    )
    args = parser.parse_args()
    training = workload()
    print(parameter_summary(training), flush=True)
    build_training(
        OUTPUT / "builds.lm",
        training,
        build_candidates=candidates(
            projection_chunks=args.projection_chunks,
            moe_chunks=args.moe_chunks,
            retention=args.retention,
        ),
    )
