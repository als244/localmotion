"""Resolve every stage form once; traversal and gradient writers stay unselected."""

from dataclasses import asdict
from typing import Any

from localmotion.build.metadata import module_paths
from localmotion.pytorch.graph_pairs import PartitionedTrainingCapture
from localmotion.pytorch.graph_pairs.artifacts import ForwardStage
from localmotion.schema import TASK_FORM_KEY
from localmotion.task.slots import ObjectSlot
from localmotion.task.storage import StorageRootKind

from ..catalog import CompiledTasks
from ..task_binding import TaskStorageHandoff, resolve_stage_input_slots
from .outputs import bind_forward_outputs
from .records import PreparedStageVariant, TrainingBoundaries, TrainingObjects
from .variants import prepare_stage_variant


def stage_templates(
    captures: tuple[PartitionedTrainingCapture, ...],
    objects: TrainingObjects,
    boundaries: TrainingBoundaries,
    compiled: CompiledTasks,
) -> list[list[list[dict[str, Any]]]]:
    result = []
    parameter_ids = set(objects.parameter_objects.values())
    for position, capture in enumerate(captures):
        stages = []
        for stage_index, stage in enumerate(capture.stages):
            paths = module_paths(stage.example.stage.graph_module)
            if isinstance(stage, ForwardStage):
                graph = stage.forward
                inputs = resolve_stage_input_slots(
                    stage.example,
                    graph,
                    root_objects=boundaries.root_objects[position],
                    stage_outputs=boundaries.object_ids[position][:stage_index],
                    compact_leaf_indices=False,
                )
                outputs, _, mutations, replacements, handoffs = bind_forward_outputs(
                    graph,
                    inputs,
                    boundaries.object_ids[position][stage_index],
                    objects.catalog,
                    compiled.geometry(graph),
                    compiled.contract(graph),
                    problem=stage.example.stage.stage_id,
                )
                stages.append(
                    [
                        {
                            "variant": "forward",
                            "accumulates": False,
                            "saved_aliases": [],
                            "forward": _forward_spec(
                                compiled.key(graph, paths),
                                inputs,
                                outputs,
                                mutations,
                                replacements,
                                handoffs,
                                stage.example.stage.user_output_indices,
                            ),
                        }
                    ]
                )
                continue
            forms = []
            for option in stage.graph_pairs.variants:
                prepared = prepare_stage_variant(
                    position,
                    stage_index,
                    stage,
                    option,
                    objects,
                    boundaries,
                    compiled,
                    parameter_ids,
                    boundaries.object_ids[position][stage_index],
                    terminal=stage_index == len(capture.stages) - 1,
                )
                forms.append(
                    _form(
                        prepared,
                        option.option_id,
                        option.accumulates,
                        objects,
                        compiled,
                        paths,
                    )
                )
            stages.append(forms)
        result.append(stages)
    return result


def _forward_spec(
    key: str,
    inputs: tuple[ObjectSlot, ...],
    outputs: tuple[ObjectSlot, ...],
    mutations: tuple[str, ...],
    replacements: tuple[int, ...],
    handoffs: tuple[TaskStorageHandoff, ...],
    public: tuple[int, ...],
) -> dict[str, Any]:
    return {
        TASK_FORM_KEY: key,
        "inputs": [asdict(slot) for slot in inputs],
        "outputs": [asdict(slot) for slot in outputs],
        "mutations": mutations,
        "replacements": replacements,
        "handoffs": [asdict(slot) for slot in handoffs],
        "public_outputs": public,
    }


def _form(
    item: PreparedStageVariant,
    variant: str,
    accumulates: bool,
    objects: TrainingObjects,
    compiled: CompiledTasks,
    paths: tuple[str, ...],
) -> dict[str, Any]:
    pair = item.pair
    contract = compiled.contract(pair.backward)
    roots = {view.leaf_index: view.root_id for view in contract.output_views}
    retained = {roots[slot.leaf_index] for slot in item.contributions}
    return {
        "variant": variant,
        "accumulates": accumulates,
        "saved_aliases": list(
            dict.fromkeys(
                objects.catalog.alias_id(value)
                for value in item.saved_internal_object_ids
            )
        ),
        "forward": _forward_spec(
            compiled.key(pair.forward, paths),
            item.forward_inputs,
            item.forward_outputs,
            item.mutation_object_ids,
            item.replacement_output_leaves,
            item.forward_storage_handoffs,
            item.public_output_leaves,
        ),
        "backward": {
            TASK_FORM_KEY: compiled.key(pair.backward, paths),
            "inputs": [asdict(slot) for slot in item.backward_inputs],
            "contributions": [asdict(slot) for slot in item.contributions],
            "handoffs": [asdict(slot) for slot in item.backward_storage_handoffs],
            "replacements": tuple(
                mutation.replacement_output_leaf
                for mutation in contract.mutations
                if mutation.replacement_output_leaf is not None
                and contract.roots[roots[mutation.replacement_output_leaf]].kind
                is not StorageRootKind.INPUT
            ),
            "discarded": tuple(
                view.leaf_index
                for view in contract.output_views
                if view.root_id not in retained
            ),
        },
    }
