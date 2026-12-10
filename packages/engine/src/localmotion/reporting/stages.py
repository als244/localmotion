"""Stage coordinates and owning model modules for individual task occurrences."""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from localmotion.artifacts.program import Program
from localmotion.planning.training.order import coordinates


def task_positions(program: Program) -> dict[str, tuple[int, int]]:
    """Map each partitioned task to its microbatch and stage."""
    places = {
        task_id: place
        for task_id, name in program.bindings.get("task_names", {}).items()
        if (place := coordinates(name)) is not None
    }
    for entry in program.bindings.get("entrypoints", ()):
        options = entry.get("options", {})
        stage = options.get("stage_index")
        if stage is not None and options.get("phase") in {"forward", "backward"}:
            places.setdefault(entry["task_id"], (options.get("repetition") or 0, stage))
    return places


def _summarize_owners(owners: Iterable[str]) -> tuple[str, ...]:
    """Common owner per block component, keeping separately visited components."""
    scopes: dict[tuple[str, ...], tuple[str, ...]] = {}
    for owner in owners:
        path = tuple(owner.split("."))
        # Distinguish e.g. blocks.3.attention and blocks.3.mlp when one stage
        # reaches both. Within each, its parameter owners can be summarized.
        end = next((i + 2 for i, part in enumerate(path) if part.isdecimal()), 1)
        key = path[:end]
        common = scopes.get(key, path)
        while path[: len(common)] != common:
            common = common[:-1]
        scopes[key] = common
    return tuple(".".join(scope) for scope in scopes.values())


def stage_modules(
    program: Program, positions: Mapping[str, tuple[int, int]]
) -> dict[int, tuple[str, ...]]:
    """Locate each stage by its own parameters, falling back to its buffers."""
    aliases = {obj.object_id: obj.alias_group_id for obj in program.objects}
    registered: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for row in program.bindings.get("registrations", ()):
        registered[aliases[row["object_id"]]].append(
            (row["name"], row.get("parameter", True))
        )
    forward = {
        positions[task.task_id][1]
        for task in program.tasks
        if task.task_id in positions and task.phase == "forward"
    }
    parameters: dict[int, dict[str, None]] = defaultdict(dict)
    buffers: dict[int, dict[str, None]] = defaultdict(dict)
    for task in program.tasks:
        place = positions.get(task.task_id)
        if place is None or (task.phase != "forward" and place[1] in forward):
            continue
        stage = place[1]
        for obj in (*task.inputs, *(m.object_id for m in task.mutations)):
            for name, parameter in registered.get(aliases[obj], ()):
                (parameters if parameter else buffers)[stage][name] = None
    owners: dict[int, tuple[str, ...]] = {}
    by_scope: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for stage in parameters.keys() | buffers.keys():
        names = parameters[stage] or buffers[stage]
        owners[stage] = tuple(
            dict.fromkeys(name.rpartition(".")[0] or "(model root)" for name in names)
        )
        by_scope[_summarize_owners(owners[stage])].append(stage)

    locations = {}
    for scope, stages in by_scope.items():
        # A partition inside a single mixer can put its input projections in
        # one stage and its output projections in the next. Show which is which.
        distinct = len({frozenset(owners[stage]) for stage in stages}) > 1
        for stage in stages:
            locations[stage] = owners[stage] if distinct else scope
    return locations
