"""Compare parallel layouts, chunk sizes and activation retention for Qwen4."""

import argparse

from localmotion import build_training, parameter_summary
from localmotion_client.parallelism import (
    context_parallel,
    data_parallel,
    expert_parallel,
)
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import DECODER, LAST_TWO, OUTPUT, SEQUENCE_LENGTH, VARIANT, workload

RETENTION_POLICIES = ("attention-input", "cost-input", "cost-attention")

# The single-GPU recipes compare four candidates. Decoder runs start unchunked.
DEFAULT_PROJECTION_CHUNKS = (0,) if DECODER else (0, 8192)
DEFAULT_MOE_CHUNKS = (0,) if DECODER else (32_768,)
DEFAULT_RETENTION = ("cost-attention",) if DECODER else ("cost-input", "cost-attention")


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
    microbatches = [SEQUENCE_LENGTH]
    layouts = None
    if VARIANT == "decoder-8k":
        microbatches = [8192, 16384, 32768, 65536]
        layouts = [data_parallel(8)]
        for width in (2, 4, 8):
            layouts.append(
                expert_parallel(
                    8,
                    ranks_per_expert_group=width,
                    experts=[
                        "blocks.*.moe.experts.gate_up_weight",
                        "blocks.*.moe.experts.down_weight",
                    ],
                )
            )
    elif DECODER:
        base = data_parallel(8)
        sizes = (1, 2, 4, 8) if VARIANT == "decoder-128k" else (8,)
        layouts = [context_parallel(base, size=size) for size in sizes]
    return text_build_candidates(
        microbatch_tokens=microbatches,
        parallelism=layouts,
        max_sequences_per_microbatch=max(microbatches) // SEQUENCE_LENGTH,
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
