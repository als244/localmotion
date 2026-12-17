"""Separate a terminal local update from the reconstructible model weight."""

from collections import Counter, defaultdict
from dataclasses import replace

from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.ir import MemoryLocation, ObjectRole, ResidencySpec


def local_optimizer_shards(measured: MeasuredProgram) -> MeasuredProgram:
    """Use independent device allocations over the same persistent spill shard.

    Run after optimizer placement and publication elision. Old-weight dependencies
    are already explicit at this point. Inspect every possible graph alternative,
    including consumers of tied views, before separating the two lifetimes.
    """
    program = measured.program
    bindings = program.bindings
    storage = bindings.get("weight_shards")
    views = bindings.get("owned_parameter_views")
    if (
        not storage
        or not views
        or bindings.get("kind") != "step"
        or bindings.get("optimizer_ordering") != "stage_delayed"
        or "optimizer_spill_sources" in bindings
    ):
        return measured

    def spill(entries: tuple[ResidencySpec, ...]) -> set[str]:
        return {
            row.alias_group_id
            for row in entries
            if row.location == MemoryLocation.SPILL
        }

    eligible = (
        spill(program.initial_residency)
        & spill(program.final_residency)
        & storage.keys()
    )
    groups = {a.alias_group_id: a for a in program.alias_groups}
    objects = {o.object_id: o for o in program.objects}
    for obj in objects.values():
        if obj.role == ObjectRole.OUTPUT:
            eligible.discard(obj.alias_group_id)
    reads: dict[str, set[str]] = defaultdict(set)
    updates: dict[str, str] = {}
    for task in program.tasks:
        counts = Counter(objects[key].alias_group_id for key in task.inputs)
        mutated = {item.object_id for item in task.mutations}
        for key in task.inputs:
            alias = objects[key].alias_group_id
            if alias not in eligible:
                continue
            if alias in updates:
                # A publication, another update or any post-update consumer
                # would require refreshing the full representation.
                eligible.discard(alias)
            elif key in views and key not in mutated:
                eligible.discard(alias)
            else:
                reads[alias].add(task.task_id)
        for key in task.outputs:
            eligible.discard(objects[key].alias_group_id)
        for mutation in task.mutations:
            key = mutation.object_id
            alias = objects[key].alias_group_id
            if alias not in eligible:
                continue
            if (
                task.phase != "optimizer"
                or alias in updates
                or key not in views
                or key not in task.inputs
                or counts[alias] != 1
                or not (reads[alias] - {task.task_id}).issubset(task.dependencies)
            ):
                eligible.discard(alias)
            else:
                updates[alias] = key

    sources: dict[str, str] = {}
    local_views = set()
    added = []
    next_id = 1 + max(
        (int(a[6:]) for a in groups if a.startswith("alias_") and a[6:].isdigit()),
        default=-1,
    )
    for alias in storage:
        if alias not in eligible or alias not in updates:
            continue
        key = updates[alias]
        weight, view, group = storage[alias], objects[key], groups[alias]
        if (
            not group.retain_spill_copy
            or group.mapped_backing is not None
            or group.shared_residency is not None
            or view.role != ObjectRole.PARAMETER
            or view.offset_bytes
            or not 0 < view.size_bytes < group.size_bytes
            or weight["shard_bytes"] != view.size_bytes
            or weight["groups"] != views[key]["groups"]
            or weight["padded_bytes"] != group.size_bytes
            or view.size_bytes * len(weight["groups"][0]) != group.size_bytes
        ):
            continue
        target = f"alias_{next_id:06d}"
        next_id += 1
        sources[target] = alias
        local_views.add(key)
        added.append(replace(group, alias_group_id=target, size_bytes=view.size_bytes))
        objects[key] = replace(view, alias_group_id=target)

    if not added:
        return measured
    residency = tuple(ResidencySpec(k, MemoryLocation.SPILL) for k in sources)
    # The optimizer already takes a local tensor. Its offset is now zero
    # on every rank. Checkpoint registrations still name the original weight.
    bound = replace(
        program,
        alias_groups=(*program.alias_groups, *added),
        objects=tuple(objects.values()),
        initial_residency=(*program.initial_residency, *residency),
        final_residency=(*program.final_residency, *residency),
        bindings={
            **bindings,
            "owned_parameter_views": {
                k: v for k, v in views.items() if k not in local_views
            },
            "optimizer_spill_sources": sources,
        },
    )
    return replace(measured, program=bound)
