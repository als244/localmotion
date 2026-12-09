"""Put cross-stage gradient additions inside the captured backward."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from localmotion.pytorch.capture.gradients import (
    GradientDestinationRule,
    accumulate_gradient_outputs,
)
from localmotion.pytorch.graph_pairs import PartitionedTrainingCapture
from localmotion.pytorch.graph_pairs.artifacts import ForwardStage
from localmotion.task.inputs import TaskInputRole


def include_shared_gradients(
    capture: PartitionedTrainingCapture,
    *,
    fuse_narrow_gradient_accumulation: bool = True,
    mapped_parameters: frozenset[str] = frozenset(),
    sparse_rows: Mapping[str, int] | None = None,
    gradient_destination_rules: Sequence[GradientDestinationRule] = (),
) -> PartitionedTrainingCapture:
    """Repeated parameter uses and residual branches add to prior gradients.

    Backward visits later stages first in every supported example ordering.
    Activation gradients are local to one example; parameter gradients can also
    accumulate across examples. Derive each complete form from its creator once,
    preserving both kinds of additions in one explicit mutation contract.
    """
    seen: set[tuple[TaskInputRole, str]] = set()
    stages = list(capture.stages)
    for index in reversed(range(len(stages))):
        stage = stages[index]
        if isinstance(stage, ForwardStage):
            continue
        variants = []
        names: set[tuple[TaskInputRole, str]] = set()
        creators = {
            variant.option_id: variant.pair
            for variant in stage.graph_pairs.variants
            if not variant.accumulates
        }
        for variant in stage.graph_pairs.variants:
            pair = creators[variant.option_id]
            provenance = pair.gradient_provenance or pair.forward.input_provenance
            produced = {
                v.leaf_index for v in pair.backward.storage_contract.output_views
            }
            destinations = {
                leaf: (item.role, item.source)
                for leaf, item in enumerate(provenance)
                if leaf in produced
                and item.source is not None
                and item.role in {TaskInputRole.PARAMETER, TaskInputRole.ACTIVATION}
            }
            names.update(destinations.values())
            # Mapped gradients have a storage destination even on the first
            # contribution. Execution clears it before a fresh invocation.
            fresh = {
                leaf
                for leaf, (role, name) in destinations.items()
                if role is TaskInputRole.PARAMETER
                and name in mapped_parameters
                and (role, name) not in seen
                and not variant.accumulates
            }
            prior = tuple(
                leaf
                for leaf, key in destinations.items()
                if leaf in fresh
                or key in seen
                or (variant.accumulates and key[0] is TaskInputRole.PARAMETER)
            )
            if prior:
                variant = replace(
                    variant,
                    pair=replace(
                        pair,
                        backward=accumulate_gradient_outputs(
                            pair.backward,
                            prior,
                            fuse_narrow_gradient_accumulation=fuse_narrow_gradient_accumulation,
                            gradient_destination_rules=gradient_destination_rules,
                        ),
                    ),
                )
            if sparse_rows:
                from .sparse_gradients import resize_gradient_inputs

                backward = variant.pair.backward
                positions = {}
                for mutation in backward.storage_contract.mutations:
                    if mutation.replacement_output_leaf is None:
                        continue
                    source = destinations.get(mutation.replacement_output_leaf)
                    if source and source[1] in sparse_rows:
                        positions[mutation.input_position] = sparse_rows[source[1]]
                backward = resize_gradient_inputs(
                    backward,
                    positions,
                    {
                        rule.replacement
                        for rule in gradient_destination_rules
                        if rule.supports_row_sparse
                    },
                )
                variant = replace(
                    variant, pair=replace(variant.pair, backward=backward)
                )
            variants.append(variant)
        seen.update(names)
        stages[index] = replace(
            stage, graph_pairs=replace(stage.graph_pairs, variants=tuple(variants))
        )
    return replace(capture, stages=tuple(stages))
