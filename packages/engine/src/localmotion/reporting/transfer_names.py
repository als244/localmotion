"""Display names for the particular storage generation a transfer moves."""

from collections.abc import Mapping

from localmotion.artifacts.program import Program
from localmotion.artifacts.task_names import Part, describe, part
from localmotion.diagnostics.occupancy.plan import PlanOccupancy


def _location(owners: tuple[str, ...], fallback: tuple[Part, ...]) -> str:
    """Keep a single module precise and summarize a whole block in a few words."""
    if not owners:
        return describe(fallback)
    if len(owners) == 1:
        return owners[0]
    components = []
    for owner in owners:
        path, index = part(owner)
        components.append((path if index is not None else owner, index))
    return describe(components)


def transfer_names(
    program: Program,
    result: PlanOccupancy,
    covers: Mapping[str, tuple[Part, ...]],
    owners: Mapping[str, tuple[str, ...]],
) -> dict[tuple[str, str | None], str]:
    task_names = program.bindings.get("task_names", {})
    shard_sources = program.bindings.get("optimizer_spill_sources", {})
    names = {}
    for alias, object_id in {(s.alias_group_id, s.object_id) for s in result.transfers}:
        obj = result.facts.objects.get(object_id) if object_id is not None else None
        sources = program.sources.get(shard_sources.get(alias, alias), ())
        # A transient value can reuse storage that originally held a named input.
        if sources and not (
            obj and obj.category in {"saved activations", "recomputed activations"}
        ):
            label = ", ".join(dict.fromkeys(sources))
            names[alias, object_id] = (
                f"{label} · optimizer shard" if alias in shard_sources else label
            )
            continue
        if obj is None or obj.producer is None:
            continue
        # FX node names identify graph temporaries, not model tensors. Use the
        # same stage owners as Tasks, even when a backward reads fewer inputs.
        task = obj.producer
        location = _location(owners.get(task, ()), covers.get(task, ()))
        producer = task_names.get(task, task)
        names[alias, object_id] = " · ".join(filter(None, (location, producer)))
    return names
