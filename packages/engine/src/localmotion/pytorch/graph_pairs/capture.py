"""Stage-local AOT graph-pair construction."""

from __future__ import annotations

import torch
from torch.utils._pytree import tree_flatten

from localmotion.diagnostics.progress import event, phase
from localmotion.errors import CaptureError
from localmotion.pytorch.capture.artifacts.inference import capture_forward_stages

from ..partition.artifacts import PartitionedExport
from ..partition.differentiability import differentiable_output_positions
from .artifacts import DifferentiatedStage, ForwardStage
from .build import GRAPH_PAIR_VARIANTS, forward_sink_variants
from .policy import GraphPairPolicy
from .store import GraphPairStore


def capture_training_stages(
    partitioned: PartitionedExport,
    *,
    graph_pair_store: GraphPairStore | None = None,
    graph_pair_policy: GraphPairPolicy | None = None,
    accumulating: bool = False,
    gradient_dtype: torch.dtype | None = None,
    fuse_narrow_gradient_accumulation: bool = True,
    variants: tuple[str, ...] = GRAPH_PAIR_VARIANTS,
) -> tuple[DifferentiatedStage | ForwardStage, ...]:
    """Capture each occurrence according to its gradient path to the objective.

    Occurrences outside that path use the regular forward builder. Others
    capture the requested graph-pair variants, retention policy and gradient
    dtype. A forward sink uses the terminal graph-pair policy.
    """

    store = graph_pair_store or GraphPairStore()
    # A requires_grad output can feed a detach, an index selection or a
    # custom backward returning None. Follow actual VJPs from the objective,
    # so such values never become unproduced activation-gradient inputs.
    needed: list[set[int]] = [set() for _ in partitioned.stages]
    # Functionalized mutations precede public outputs in the whole export,
    # but partitioning can move them to another stage or reorder its outputs.
    # Differentiate the loss at its terminal-stage position, not its root slot.
    needed[-1].add(partitioned.stages[-1].stage.user_output_indices[0])
    read_later = {
        source.producer_stage_index
        for example in partitioned.stages
        for source in example.stage.input_sources
        if source is not None and source.producer_stage_index is not None
    }
    captured: dict[int, DifferentiatedStage | ForwardStage] = {}
    for index in reversed(range(len(partitioned.stages))):
        if not needed[index]:
            continue
        with phase(
            f"Stage {index + 1}/{len(partitioned.stages)} "
            f"· {partitioned.stages[index].stage.stage_id}"
        ):
            stage = _capture_training_stage(
                partitioned,
                index,
                roots=tuple(sorted(needed[index])),
                graph_pair_store=store,
                graph_pair_policy=graph_pair_policy,
                accumulating=accumulating,
                gradient_dtype=gradient_dtype,
                fuse_narrow_gradient_accumulation=fuse_narrow_gradient_accumulation,
                variants=(
                    variants if index in read_later else forward_sink_variants(variants)
                ),
            )
            event(f"Graph-pair cache: {store.hits} hits, {store.misses} misses")
        captured[index] = stage
        pair = stage.graph_pairs.reference
        output = next(
            node
            for node in pair.backward.graph_module.graph.nodes
            if node.op == "output"
        )
        gradients, _ = tree_flatten(output.args[0])
        sources = stage.example.stage.input_sources
        if len(gradients) != len(sources):
            raise CaptureError("backward gradient arity differs from stage inputs")
        for gradient, source in zip(gradients, sources, strict=True):
            if (
                gradient is None
                or source is None
                or source.producer_stage_index is None
            ):
                continue
            assert source.producer_output_index is not None
            needed[source.producer_stage_index].add(source.producer_output_index)
    frozen = [i for i in range(len(partitioned.stages)) if i not in captured]
    forwards = capture_forward_stages(partitioned.stages[i] for i in frozen)
    for index, graph in zip(frozen, forwards, strict=True):
        captured[index] = ForwardStage(partitioned.stages[index], graph)
    return tuple(captured[i] for i in range(len(partitioned.stages)))


def _capture_training_stage(
    partitioned: PartitionedExport,
    stage_index: int,
    *,
    roots: tuple[int, ...],
    graph_pair_store: GraphPairStore,
    graph_pair_policy: GraphPairPolicy | None = None,
    accumulating: bool = False,
    gradient_dtype: torch.dtype | None = None,
    fuse_narrow_gradient_accumulation: bool = True,
    variants: tuple[str, ...] = GRAPH_PAIR_VARIANTS,
) -> DifferentiatedStage:
    example = partitioned.stages[stage_index]
    leaves, _ = tree_flatten(example.output)
    if not leaves or any(not isinstance(value, torch.Tensor) for value in leaves):
        raise CaptureError("training stage outputs must be tensors")
    differentiable = differentiable_output_positions(example.output)
    if not differentiable:
        kinds = ", ".join(str(value.dtype).removeprefix("torch.") for value in leaves)
        raise CaptureError(
            f"training {example.stage.stage_id} has no gradient output: "
            f"backward requires output(s) {roots}, but none of the "
            f"{len(leaves)} output(s) ({kinds}) require a gradient"
        )
    if not roots:
        raise CaptureError(
            f"training {example.stage.stage_id} has no output contributing a "
            "gradient to the objective; combine it with a differentiable consumer"
        )
    if any(position not in differentiable for position in roots):
        raise CaptureError("a stage gradient targets a nondifferentiable output")
    return DifferentiatedStage(
        example=example,
        graph_pairs=graph_pair_store.resolve(
            example,
            roots,
            specialize_unit_tangents=stage_index == len(partitioned.stages) - 1,
            graph_pair_policy=graph_pair_policy,
            accumulating=accumulating,
            gradient_dtype=gradient_dtype,
            fuse_narrow_gradient_accumulation=fuse_narrow_gradient_accumulation,
            variants=variants,
        ),
    )


__all__ = ["capture_training_stages"]
