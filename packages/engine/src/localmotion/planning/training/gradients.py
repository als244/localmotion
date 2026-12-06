"""Build the measured padding and collective chain for each optimizer gradient."""

from collections.abc import Mapping, Sequence
from typing import Any

from localmotion.ir import MutationSpec, ResourceKind, ResourceSpec, TaskSpec
from localmotion.schema import TASK_FORM_KEY

from .tasks import TrainingSequence


def optimizer_reductions(
    templates: Sequence[Mapping[str, Any]],
    dependencies: tuple[str, ...],
    *,
    device_id: str,
    sequence: TrainingSequence,
    overlap: bool = False,
) -> list[TaskSpec]:
    """Reduce the current accumulator immediately before its local update.

    A spilled accumulator is restored as zeros plus this rank's owned shard;
    summing those disjoint contributions reconstructs the previous total once.
    Reduction output has separate storage, so spilling the input remains safe.
    For a delayed update, padding runs on compute and collectives use their own
    task lane. Each gradient then waits for its producer and its own padding.
    """
    tasks = []
    compute = ResourceSpec(device_id, ResourceKind.COMPUTE)
    communication = (
        ResourceSpec(device_id, ResourceKind.COMMUNICATION) if overlap else compute
    )
    ready = dependencies
    for item in templates:
        if overlap:
            # Independent gradient padding can run while an earlier gradient
            # reduces. order_collectives preserves the collective issue order.
            dependencies = ready
        source = item["source"]
        prefix = f"gradient.{item['name']}"
        padding = item["padding"]
        if padding is not None:
            task = TaskSpec(
                prefix + ".pad",
                compute,
                padding[TASK_FORM_KEY],
                dependencies=dependencies,
                inputs=(source,),
                outputs=(padding["output"],),
                phase="gradient_local",
            )
            tasks.append(task)
            sequence.entrypoints.append(
                {
                    "task_id": task.task_id,
                    "input_slots": [{"leaf_index": 0, "object_id": source}],
                    "output_slots": [{"leaf_index": 0, "object_id": padding["output"]}],
                    "replacement_output_leaves": [],
                    "storage_handoffs": [],
                    "options": {"phase": task.phase},
                }
            )
            source, dependencies = padding["output"], (*dependencies, task.task_id)
        for index, phase in enumerate(item["phases"]):
            scatter = phase["operation"] == "reduce_scatter"
            task = TaskSpec(
                f"{prefix}.{index}.{phase['operation']}",
                communication,
                phase[TASK_FORM_KEY],
                dependencies=dependencies,
                inputs=(source,),
                outputs=(item["stored"],) if scatter else (),
                mutations=() if scatter else (MutationSpec(source),),
                phase="gradient_communication",
            )
            tasks.append(task)
            source, dependencies = item["stored"], (*dependencies, task.task_id)
    return tasks
