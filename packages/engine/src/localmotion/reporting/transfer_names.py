"""Display names for the particular storage generation a transfer moves."""

from collections.abc import Mapping

from localmotion.artifacts.program import Program
from localmotion.artifacts.task_names import Part, describe
from localmotion.diagnostics.occupancy.plan import PlanOccupancy


def transfer_names(
    program: Program, result: PlanOccupancy, covers: Mapping[str, tuple[Part, ...]]
) -> dict[tuple[str, str | None], str]:
    bindings = program.bindings
    tasks = {task.task_id: task for task in program.tasks}
    metadata = bindings.get("task_metadata", {})
    outputs: dict[tuple[str, str], int] = {}
    for entry in bindings.get("entrypoints", ()):
        task_id = entry["task_id"]
        options = entry.get("options", {})
        for slot in (
            *entry.get("output_slots", ()),
            *options.get("contribution_slots", ()),
        ):
            outputs.setdefault((task_id, slot["object_id"]), slot["leaf_index"])

    names = {}
    for alias, object_id in {(s.alias_group_id, s.object_id) for s in result.transfers}:
        obj = result.facts.objects.get(object_id) if object_id is not None else None
        sources = program.sources.get(alias, ())
        # A transient value can reuse storage that originally held a named input.
        if sources and not (
            obj and obj.category in {"saved activations", "recomputed activations"}
        ):
            names[alias, object_id] = ", ".join(dict.fromkeys(sources))
            continue
        if obj is None or obj.producer is None:
            continue
        task = tasks[obj.producer]
        position = outputs.get((task.task_id, obj.object_id))
        fx_names = metadata.get(task.measurement_id, {}).get("output_names", ())
        value = (
            None
            if position is None or position >= len(fx_names)
            else fx_names[position]
        )
        if value is None and position is not None:
            value = f"output {position}"
        producer = bindings.get("task_names", {}).get(task.task_id, task.task_id)
        names[alias, object_id] = " · ".join(
            filter(None, (value, describe(covers.get(task.task_id, ())), producer))
        )
    return names
