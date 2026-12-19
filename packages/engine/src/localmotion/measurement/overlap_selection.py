"""Bound additional paired work using the measured costs of real task forms."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence, Set
from typing import Any

from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.communication.overlap import OverlapRoute
from localmotion.communication.task_costs import task_collectives
from localmotion.planning.training.publications import elide_weight_gathers
from localmotion.schema import TASK_FORM_KEY

# Bound new probes independently of layer, alias and optimizer tensor counts.
# Keep the existing transfer probes on programs without provider communication.
MAX_FORMS_PER_DIRECTION = 4
MAX_SIZES_PER_FAMILY = 2


def planned_routes(
    measured: MeasuredProgram, routes: tuple[OverlapRoute, ...]
) -> tuple[OverlapRoute, ...]:
    """Keep a standalone route if any call survives terminal publication removal."""
    bound = elide_weight_gathers(measured)
    if bound is measured:
        return routes
    used = set(task_collectives(bound.program).values())
    return tuple(r for r in routes if not r.standalone or r.requests in used)


def _priority(route: OverlapRoute) -> tuple[float, int, str]:
    return route.occurrences * route.duration_seconds, route.bytes, route.timing_class


def _redistribute(
    selected: set[str],
    additional: list[str],
    routes: tuple[OverlapRoute, ...],
    hot: set[tuple[str, int]],
) -> dict[str, set[tuple[str, int]]]:
    """Cover distinct communicators before probing a second message size."""
    # The most expensive size represents each timing class. A rate for one
    # group, dtype or buffer layout cannot stand in for another.
    ordered = sorted(routes, key=_priority, reverse=True)
    anchors: dict[str, OverlapRoute] = {}
    budget = len(selected) * len(hot)
    # Protect the original hot classes if there are more classes than slots.
    preferred = {name for name, _ in hot}
    for route in sorted(ordered, key=lambda r: r.timing_class not in preferred):
        anchors.setdefault(route.timing_class, route)
    result: dict[str, set[tuple[str, int]]] = defaultdict(set)
    primary = sorted(selected)

    def assign(keys: list[str], route: OverlapRoute) -> None:
        nonlocal budget
        pair = (route.timing_class, route.bytes)
        for key in keys:
            if not budget:
                break
            if pair not in result[key]:
                result[key].add(pair)
                budget -= 1

    for route in anchors.values():
        assign(primary, route)
    # For additional forms, sample each operation and partition once before
    # alternative buffer layouts. Prefer explicit tasks to optional spill
    # transfers. This ordering never shares an observation between classes.
    partitions = set()
    for route in sorted(anchors.values(), key=lambda r: not r.standalone):
        partition = tuple((r.operation, r.ranks) for r in route.requests)
        if partition not in partitions:
            assign(additional, route)
            partitions.add(partition)
    for route in anchors.values():
        assign(additional, route)
    for route in ordered:
        assign(primary + additional, route)
    return result


def selected_routes(
    jobs: Sequence[Mapping[str, Any]],
    routes: tuple[OverlapRoute, ...],
    durations: Mapping[str, float],
    *,
    provider_groups: bool,
    active: Set[str] | None = None,
    planned: tuple[OverlapRoute, ...] | None = None,
) -> dict[str, tuple[OverlapRoute, ...]]:
    """Choose common forward and backward forms by total isolated GPU time.

    All ranks use the same maximum durations. A layer reused in several graph
    pairs counts once per distinct form in that position. Prioritize forms
    present before batch expansion, then sample accumulating variants if space
    remains. Explicit stages or trial counts bypass automatic selection.
    """
    positions: dict[str, set[tuple[int, str]]] = defaultdict(set)
    keys: set[str] = set()
    for job in jobs:
        for side in ("forward", "backward", "optimizer", "gradient"):
            if side in job:
                key = job[side][TASK_FORM_KEY]
                keys.add(key)
                if side in ("forward", "backward"):
                    positions[side].add((job["stage"], key))
    if not positions:
        positions["component"] = set(enumerate(sorted(keys)))
    selected = set()
    for forms in positions.values():
        counts = Counter(key for _, key in forms)
        times = {k: count * durations[k] for k, count in counts.items()}
        remaining = 0.9 * sum(times.values())
        for key in sorted(
            times, key=lambda k: (active is not None and k not in active, -times[k], k)
        )[:MAX_FORMS_PER_DIRECTION]:
            selected.add(key)
            remaining -= times[key]
            if remaining <= 0:
                break

    sizes: dict[tuple[str, bool], list[OverlapRoute]] = defaultdict(list)
    for route in routes:
        sizes[route.requests[0].operation, route.standalone].append(route)
    hot = {
        (route.timing_class, route.bytes)
        for bucket in sizes.values()
        for route in sorted(
            bucket,
            key=lambda r: (r.occurrences * r.duration_seconds, r.bytes),
            reverse=True,
        )[:MAX_SIZES_PER_FAMILY]
    }
    if planned is not None and len(planned) < len(routes):
        # Ordinary data parallelism keeps the full compound transfer sweep.
        # Only rebalance bounded probes if a selected publication disappeared.
        if provider_groups and any(
            (r.timing_class, r.bytes) in hot and r not in planned for r in routes
        ):
            counts = Counter(key for _, key in positions.get("backward", ()))
            additional = sorted(
                (
                    key
                    for key, count in counts.items()
                    if count > 1
                    and key not in selected
                    and active is not None
                    and key not in active
                ),
                key=lambda k: (-counts[k] * durations[k], k),
            )[:MAX_FORMS_PER_DIRECTION]
            pairs = _redistribute(selected, additional, planned, hot)
            return {
                key: tuple(
                    r for r in planned if (r.timing_class, r.bytes) in pairs[key]
                )
                for key in sorted(keys)
            }
        routes = planned
    return {
        key: tuple(
            r
            for r in routes
            if (not provider_groups and not r.standalone)
            or (key in selected and (r.timing_class, r.bytes) in hot)
        )
        for key in sorted(keys)
    }
