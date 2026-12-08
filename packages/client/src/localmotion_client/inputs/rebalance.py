"""Bounded exchanges of whole groups between prepared input buffers."""

from collections.abc import Callable, Iterator, Sequence
from itertools import chain


def _resident(groups: list[int], outgoing: int | None = None) -> int | None:
    if groups and groups[0] != outgoing:
        return groups[0]
    return groups[1] if len(groups) > 1 else None


def _excess(used: Sequence[int], capacity: Sequence[int]) -> int:
    return sum(
        max(0, size - limit) ** 2 for size, limit in zip(used, capacity, strict=True)
    )


def _exchanges(
    assigned: list[list[int]], excess: list[int]
) -> Iterator[tuple[int, int, int, int | None]]:
    for source, penalty in enumerate(excess):
        if penalty:
            for group in assigned[source]:
                for target, others in enumerate(assigned):
                    if target != source:
                        for other in chain(others, (None,)):
                            yield source, group, target, other


def rebalance_groups(
    order: Sequence[int],
    costs: Sequence[tuple[int, ...]],
    capacities: Sequence[tuple[int, ...]],
    accepts: Callable[[int, int, int | None], bool],
    max_checks: int,
) -> tuple[list[list[int]] | None, int]:
    """Balance an assignment in scratch space. Only return an exact fit.

    The first resource counts records. Seed by spreading the packed tensor
    fields across eligible buffers, keeping every group's record slots and
    shared values together. An intermediate assignment can exceed a packed
    extent. Each accepted move or swap strictly reduces total squared excess.
    """
    if not max_checks or len(capacities) < 2 or len(capacities[0]) < 2:
        return None, 0
    zero = (0,) * len(capacities[0])
    assigned: list[list[int]] = [[] for _ in capacities]
    used = [zero] * len(capacities)
    for group in order:
        cost = costs[group]
        eligible = (
            i
            for i, limit in enumerate(capacities)
            if used[i][0] + cost[0] <= limit[0]
            and all(size <= cap for size, cap in zip(cost, limit, strict=True))
            and accepts(group, i, _resident(assigned[i]))
        )
        target = min(
            eligible,
            key=lambda i: sum(
                (a + b) / max(1, limit)
                for a, b, limit in zip(
                    used[i][1:], cost[1:], capacities[i][1:], strict=True
                )
            ),
            default=None,
        )
        if target is None:
            return None, 0
        assigned[target].append(group)
        used[target] = tuple(a + b for a, b in zip(used[target], cost, strict=True))

    excess = [_excess(load, cap) for load, cap in zip(used, capacities, strict=True)]
    checks = 0
    while any(excess):
        for source, group, target, other in _exchanges(assigned, excess):
            if checks == max_checks:
                return None, checks
            checks += 1
            outgoing = zero if other is None else costs[other]
            delta = tuple(a - b for a, b in zip(costs[group], outgoing, strict=True))
            left = tuple(a - d for a, d in zip(used[source], delta, strict=True))
            right = tuple(a + d for a, d in zip(used[target], delta, strict=True))
            if left[0] > capacities[source][0] or right[0] > capacities[target][0]:
                continue
            after = (
                _excess(left, capacities[source]),
                _excess(right, capacities[target]),
            )
            if sum(after) >= excess[source] + excess[target]:
                continue
            if not accepts(group, target, _resident(assigned[target], other)):
                continue
            if other is not None:
                if not accepts(other, source, _resident(assigned[source], group)):
                    continue
                assigned[target].remove(other)
                assigned[source].append(other)
            assigned[source].remove(group)
            assigned[target].append(group)
            used[source], used[target] = left, right
            excess[source], excess[target] = after
            break
        else:
            return None, checks
    return assigned, checks
