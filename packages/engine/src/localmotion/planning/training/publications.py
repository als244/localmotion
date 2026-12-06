"""Avoid reconstructing a full weight solely to evict its updated local shard."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.program import Program
from localmotion.ir import MemoryLocation, ObjectRole
from localmotion.schema import TASK_FORM_KEY


def publication_name(component: str, publication: Mapping[str, Any]) -> str:
    stage = "publish_holder" if publication.get("holder_exchange") else "publish"
    return f"{component}.{stage}.{publication['name']}"


def _covers_stored_shards(
    owners: tuple[tuple[int, ...], ...], source_bytes: int, weight: Mapping[str, Any]
) -> bool:
    holders, shard_bytes = weight["groups"], weight["shard_bytes"]
    if holders == owners and source_bytes == shard_bytes:
        return True
    # A rank can spill directly when it produced every logical byte it keeps.
    # Groups with different members can assign the same byte range to a rank.
    offsets = {
        rank: i * source_bytes for group in owners for i, rank in enumerate(group)
    }
    for group in holders:
        for i, rank in enumerate(group):
            start = i * shard_bytes
            stop = min(start + shard_bytes, weight["logical_bytes"])
            if stop > start and not (
                offsets[rank] <= start and stop <= offsets[rank] + source_bytes
            ):
                return False
    return True


def _terminal_shard_gathers(program: Program) -> set[str]:
    storage = program.bindings.get("weight_shards", {})
    views = program.bindings.get("owned_parameter_views", {})
    if not (storage and views) or not any(
        task.phase == "weight_communication" for task in program.tasks
    ):
        return set()

    objects = {obj.object_id: obj for obj in program.objects}
    final = {item.alias_group_id: item.location for item in program.final_residency}
    names = program.bindings.get("task_names", {})
    # Match the optimizer's declared publications, including their actual views.
    candidates = {}
    for component in program.bindings.get("optimizer_templates", ()):
        produced = set(component["mutations"])
        for publication in component.get("publications", ()):
            source = objects[publication["source"]]
            destination = objects[publication["destination"]]
            alias = source.alias_group_id
            weight = storage.get(alias)
            view = views.get(source.object_id)
            form = program.bindings.get("collective_tasks", {}).get(
                publication[TASK_FORM_KEY], {}
            )
            if (
                weight
                and view
                and not publication.get("holder_exchange")
                and form.get("operation") == "all_gather"
                and form.get("inplace") is True
                and form["groups"] == view["groups"]
                and final.get(alias) == MemoryLocation.SPILL
                and source.object_id in produced
                and destination.alias_group_id == alias
                and source.offset_bytes == destination.offset_bytes == 0
                and destination.size_bytes == form["tensor_bytes"]
                and destination.size_bytes == source.size_bytes * len(form["groups"][0])
                and destination.size_bytes >= weight["logical_bytes"]
                and _covers_stored_shards(view["groups"], source.size_bytes, weight)
            ):
                name = publication_name(component["task_id"], publication)
                candidates[name] = (source, destination, publication[TASK_FORM_KEY])
            produced.add(destination.object_id)

    if not candidates:
        return set()
    later_accesses = {
        obj.alias_group_id for obj in program.objects if obj.role is ObjectRole.OUTPUT
    }
    redundant = set()
    for task in reversed(program.tasks):
        candidate = candidates.get(names.get(task.task_id))
        if candidate and task.phase == "weight_communication":
            source, destination, measurement_key = candidate
            if (
                source.alias_group_id not in later_accesses
                and task.measurement_id == measurement_key
                and task.inputs == (source.object_id, destination.object_id)
                and not task.outputs
                and tuple(m.object_id for m in task.mutations)
                == (destination.object_id,)
            ):
                redundant.add(task.task_id)
                continue
        # Other optimizer components, tied model uses and alternative tasks
        # all count as consumers of the updated representation.
        for value in (
            *task.inputs,
            *task.outputs,
            *(m.object_id for m in task.mutations),
        ):
            later_accesses.add(objects[value].alias_group_id)
    return redundant


def elide_weight_gathers(measured: MeasuredProgram) -> MeasuredProgram:
    program = measured.program
    redundant = _terminal_shard_gathers(program)
    if not redundant:
        return measured

    # Keep all ordering edges through removed tasks, including the issue order
    # across collective groups. Program.tasks is already in traversal order.
    predecessors: dict[str, tuple[str, ...]] = {}
    tasks = []
    for task in program.tasks:
        if any(dep in predecessors for dep in task.dependencies):
            deps = tuple(
                dict.fromkeys(
                    parent
                    for dep in task.dependencies
                    for parent in predecessors.get(dep, (dep,))
                )
            )
            task = replace(task, dependencies=deps)
        if task.task_id in redundant:
            predecessors[task.task_id] = task.dependencies
        else:
            tasks.append(task)

    names = program.bindings["task_names"]
    removed_names = {names[t] for t in redundant}
    inactive = {t.measurement_id for t in program.tasks if t.task_id in redundant} - {
        t.measurement_id for t in tasks
    }
    bindings = dict(program.bindings)
    bindings["optimizer_templates"] = [
        {
            **c,
            "publications": [
                p
                for p in c.get("publications", ())
                if publication_name(c["task_id"], p) not in removed_names
            ],
        }
        for c in bindings["optimizer_templates"]
    ]
    bindings["entrypoints"] = [
        e for e in bindings["entrypoints"] if e["task_id"] not in redundant
    ]
    bindings["task_names"] = {k: v for k, v in names.items() if k not in redundant}
    bindings["collective_tasks"] = {
        k: v for k, v in bindings["collective_tasks"].items() if k not in inactive
    }
    bound = replace(
        program,
        tasks=tuple(tasks),
        bindings=bindings,
        task_definitions=tuple(
            d for d in program.task_definitions if d.measurement_key not in inactive
        ),
    )
    return replace(
        measured,
        program=bound,
        task_measurements={
            k: v for k, v in measured.task_measurements.items() if k not in inactive
        },
    )
