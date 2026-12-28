"""Portable build candidates for the supplied packed text workloads."""

from collections.abc import Sequence
from itertools import product
from typing import TypedDict

from .._records import integer
from ..config.preparation import BuildCandidates, BuildCase, BuildOptions, Policy
from ..parallelism import Parallelism


class _PartitionOption(TypedDict, total=False):
    partition: Policy


def text_build_candidates(
    *,
    microbatch_tokens: Sequence[int],
    max_sequences_per_microbatch: int | None = None,
    max_sequence_length: int | None = None,
    projection_chunks: Sequence[int] = (0,),
    moe_chunks: Sequence[int] = (0,),
    linear_attention_head_chunks: Sequence[int] = (0,),
    retention: Sequence[str] = ("cost-input",),
    partition: Policy | None = None,
    parallelism: Sequence[Parallelism] | None = None,
) -> BuildCandidates:
    """Make the build candidates for packed text from sizes and chunk choices.

    Each combination of microbatch length, chunk sizes and retention policy
    produces one `BuildCase` for `~localmotion.build_training`.
    Each chunked case preserves attention boundaries within the batch.
    Standalone Build takes both packed sequence limits. These bounds size
    the attention kernels and the per-microbatch sequence metadata.

    Parameters
    ----------
    microbatch_tokens : sequence of int
        Token capacities to try for one complete microbatch per input
        partition. With `data_parallel` each worker owns a partition. With
        `~localmotion_client.parallelism.context_parallel` the workers in each
        context group share this capacity.
    max_sequences_per_microbatch : int, optional
        Maximum number of sequences packed into one microbatch; padding does not count
        against it. By default the text preset uses eight times the number of
        maximum-length sequences that fill the microbatch. It raises this
        count when needed to accommodate the typical sequence length, up
        to the batch's ``max_sequences`` limit.
    max_sequence_length : int, optional
        Maximum number of target tokens in a single sequence for Build.
    projection_chunks : sequence of int, default (0,)
        Chunk sizes, in tokens, to try for projections. Zero leaves them at
        the full microbatch.
    moe_chunks : sequence of int, default (0,)
        Chunk sizes, in tokens, to try for expert computations, independently
        of ``projection_chunks``. Zero leaves them at the full microbatch.
    linear_attention_head_chunks : sequence of int, default (0,)
        Number of Q/K heads per group for the FLA gated DeltaNet recurrence.
        Each group processes all tokens and the corresponding value heads.
        Zero keeps all heads together.
    retention : sequence of str, default ("cost-input",)
        Retention policies to try. Each names what a stage keeps for backward
        in its saving and its recomputing variant: ``"cost-input"`` (values
        chosen by cost; inputs only), ``"cost-attention"`` (values chosen by
        cost; attention outputs) or ``"attention-input"`` (attention outputs;
        inputs only).
    partition : Policy, optional
        Checkpoint-stage boundaries shared by the candidates. Omit to inherit
        the workload's existing partition. Chunk sizes remain independent.
    parallelism : sequence of Parallelism, optional
        Rank layouts to compile for each token capacity and policy combination.

    Returns
    -------
    BuildCandidates
        One case per combination.

    Raises
    ------
    ValueError
        If ``microbatch_tokens`` is empty or holds a size below one or a
        repeated size, ``max_sequences_per_microbatch`` is below one, a chunk
        list is empty or holds a negative or repeated size, or ``retention`` is
        empty or holds an unknown or repeated name.
    """
    axes = BuildCandidates(microbatch_sizes=microbatch_tokens, parallelism=parallelism)
    sizes = axes.microbatch_sizes
    assert sizes is not None
    if max_sequences_per_microbatch is not None:
        integer(max_sequences_per_microbatch, "max_sequences_per_microbatch", minimum=1)
    for label, choices in (
        ("projection_chunks", projection_chunks),
        ("moe_chunks", moe_chunks),
        ("linear_attention_head_chunks", linear_attention_head_chunks),
    ):
        if not choices:
            raise ValueError(f"{label} must contain at least one size")
        for size in choices:
            integer(size, label)
        if len(set(choices)) != len(choices):
            raise ValueError(f"{label} must not contain duplicates")
    if (
        not retention
        or any(
            choice not in ("cost-input", "cost-attention", "attention-input")
            for choice in retention
        )
        or len(set(retention)) != len(retention)
    ):
        raise ValueError("retention requires distinct supported text policy names")
    limits = {}
    if max_sequence_length is not None:
        if max_sequences_per_microbatch is None:
            raise ValueError(
                "standalone text shapes require max_sequences_per_microbatch"
            )
        limits = {
            "max_sequence_length": max_sequence_length,
            "max_sequences": max_sequences_per_microbatch,
        }
    # Omission inherits the preset. An explicit None is invalid for partition.
    boundary: _PartitionOption = {} if partition is None else {"partition": partition}
    return BuildCandidates(
        microbatch_limits=limits,
        cases=[
            BuildCase(
                tokens,
                BuildOptions(
                    **boundary,
                    chunking=(
                        None
                        if projection == expert == heads == 0
                        else Policy(
                            "localmotion/text_chunks@1",
                            {
                                "token_capacity": tokens,
                                "chunk_size": projection or tokens,
                                "expert_chunk_size": expert or tokens,
                                **(
                                    {"linear_attention_head_chunk_size": heads}
                                    if heads
                                    else {}
                                ),
                            },
                        )
                    ),
                    graph_pair_policy=Policy(
                        "localmotion/text_retention@1",
                        {"name": choice, "chunked": projection != 0 or expert != 0},
                    ),
                ),
                max_datums=max_sequences_per_microbatch,
                parallelism=layout,
            )
            for layout, tokens, projection, expert, heads, choice in product(
                axes.parallelism or (None,),
                sizes,
                projection_chunks,
                moe_chunks,
                linear_attention_head_chunks,
                retention,
            )
        ],
    )
