"""Bound additional paired work using the measured costs of real task forms."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence, Set
from typing import Any

from localmotion.communication.overlap import OverlapRoute
from localmotion.schema import TASK_FORM_KEY

# Bound new probes independently of layer, alias and optimizer tensor counts.
# Keep the existing transfer probes on programs without provider communication.
MAX_FORMS_PER_DIRECTION = 4
MAX_SIZES_PER_FAMILY = 2


def selected_routes(
    jobs: Sequence[Mapping[str, Any]],
    routes: tuple[OverlapRoute, ...],
    durations: Mapping[str, float],
    *,
    provider_groups: bool,
    active: Set[str] | None = None,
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
    return {
        key: tuple(
            r
            for r in routes
            if (not provider_groups and not r.standalone)
            or (key in selected and (r.timing_class, r.bytes) in hot)
        )
        for key in sorted(keys)
    }
