"""Place local updates after every required gradient write and old-weight read."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Any

from localmotion.ir import MutationSpec, ResourceKind, ResourceSpec, TaskSpec
from localmotion.schema import TASK_FORM_KEY
from localmotion_client.config.plan_candidates import (
    OPTIMIZER_ORDERINGS,
    OptimizerOrdering,
)

from .gradients import optimizer_reductions
from .order import coordinates
from .publications import publication_name
from .tasks import TrainingSequence


def default_optimizer_ordering(
    world_size: int, operation: str | None
) -> OptimizerOrdering:
    """Overlap gradient reductions for an integrated update across ranks."""
    return (
        "stage_delayed"
        if operation == "step" and world_size > 1
        else "stage_interleaved"
    )


def _backward_stage_ends(tasks: Sequence[TaskSpec]) -> list[int]:
    """One boundary per contiguous backward stage, across forms and microbatches."""
    ends: list[int] = []
    previous = None
    for index, task in enumerate(tasks):
        if task.phase != "backward":
            previous = None
            continue
        where = coordinates(task.task_id)
        stage = where[1] if where is not None else task.task_id
        if stage != previous:
            ends.append(index)
        else:
            ends[-1] = index
        previous = stage
    return ends


def place_optimizer(
    sequence: TrainingSequence,
    components: Sequence[Mapping[str, Any]],
    *,
    ordering: OptimizerOrdering,
    aliases: Mapping[str, str],
    device_id: str,
) -> TrainingSequence:
    if ordering not in OPTIMIZER_ORDERINGS:
        raise ValueError(f"optimizer_ordering must be one of {OPTIMIZER_ORDERINGS}")
    if not components:
        return sequence
    # Include reads of aliased views, not only the canonical parameter object.
    touches: dict[str, list[tuple[int, str]]] = {}
    for index, task in enumerate(sequence.tasks):
        for value in (
            *task.inputs,
            *task.outputs,
            *(mutation.object_id for mutation in task.mutations),
        ):
            touches.setdefault(aliases[value], []).append((index, task.task_id))
    insertions: dict[int, list[TaskSpec]] = {}
    entries = {entry["task_id"]: entry for entry in sequence.entrypoints}
    backward_ends = (
        _backward_stage_ends(sequence.tasks) if ordering == "stage_delayed" else []
    )
    previous = "invocation_start"
    previous_position = 0
    published: dict[str, str] = {}
    for component in components:
        inputs = tuple(dict.fromkeys(slot["object_id"] for slot in component["inputs"]))
        reductions = component.get("reductions", ())
        reads = tuple(
            dict.fromkeys(
                aliases[v] for v in (*inputs, *(item["source"] for item in reductions))
            )
        )
        accesses = [touch for alias in reads for touch in touches.get(alias, ())]
        position = (
            len(sequence.tasks) - 1
            if ordering == "tail"
            else max((index for index, _ in accesses), default=0)
        )
        ready = max(position, previous_position)
        dependencies = tuple(
            dict.fromkeys(
                (
                    previous,
                    *(task for _, task in accesses),
                    *(published[alias] for alias in reads if alias in published),
                )
            )
        )
        following = bisect_right(backward_ends, position)
        overlap = (
            bool(reductions)
            and following < len(backward_ends)
            and ready < backward_ends[following]
        )
        position = backward_ends[following] if overlap else ready
        prefix = optimizer_reductions(
            reductions,
            dependencies,
            device_id=device_id,
            sequence=sequence,
            overlap=overlap,
        )
        insertions.setdefault(ready, []).extend(prefix)
        block = insertions.setdefault(position, [])
        if prefix:
            dependencies = (*dependencies, *(task.task_id for task in prefix))
        identifier = component["task_id"]
        task = TaskSpec(
            identifier,
            ResourceSpec(device_id, ResourceKind.COMPUTE),
            component[TASK_FORM_KEY],
            dependencies=dependencies,
            inputs=inputs,
            mutations=tuple(MutationSpec(value) for value in component["mutations"]),
            phase="optimizer",
        )
        block.append(task)
        previous = identifier
        publication_ready = identifier
        for publication in component.get("publications", ()):
            publish_id = publication_name(identifier, publication)
            destination = publication["destination"]
            block.append(
                TaskSpec(
                    publish_id,
                    ResourceSpec(device_id, ResourceKind.COMMUNICATION),
                    publication[TASK_FORM_KEY],
                    dependencies=(publication_ready,),
                    inputs=(publication["source"], destination),
                    mutations=(MutationSpec(destination),),
                    phase="weight_communication",
                )
            )
            published[aliases[destination]] = publish_id
            publication_ready = publish_id
        entries[identifier] = {
            "task_id": identifier,
            "input_slots": component["inputs"],
            "host_inputs": component["host_inputs"],
            "output_slots": [],
            "replacement_output_leaves": component["replacements"],
            "storage_handoffs": [],
            "options": {"phase": "optimizer"},
        }
        sequence.transient_outputs[identifier] = tuple(component["replacements"])
        previous_position = position
    # Padding entrypoints were added while assembling the optimizer prefixes.
    entries.update({entry["task_id"]: entry for entry in sequence.entrypoints})
    tasks = [
        task
        for index, original in enumerate(sequence.tasks)
        for task in (original, *insertions.get(index, ()))
    ]
    sequence.tasks = tasks
    sequence.entrypoints = [
        entries[task.task_id] for task in tasks if task.task_id in entries
    ]
    return sequence
