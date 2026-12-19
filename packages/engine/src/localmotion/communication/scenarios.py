"""Apply portable timing assumptions to the actual collective routes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from localmotion.ir import CopyOverlapRates, TaskCost, TaskOverlapCost
from localmotion_client import OverlapRates

if TYPE_CHECKING:
    from localmotion.artifacts.program import Program

    from .info import CommunicationInfo


def _matches(
    rule: OverlapRates,
    info: CommunicationInfo,
    operation: str,
    ranks: tuple[int, ...],
    size: int,
) -> bool:
    if rule.operation is not None and rule.operation != operation:
        return False
    if rule.group_size is not None and rule.group_size != len(ranks):
        return False
    if rule.min_bytes is not None and size < rule.min_bytes:
        return False
    if rule.max_bytes is not None and size > rule.max_bytes:
        return False
    if rule.scope is None:
        return True
    local = any(set(ranks).issubset(group) for group in info.topology.values())
    return local == (rule.scope == "intra_node")


def copy_rates(
    info: CommunicationInfo,
    operation: str,
    ranks: tuple[int, ...],
    size: int,
    measured: CopyOverlapRates | None,
) -> CopyOverlapRates | None:
    scenario = info._timing_scenario
    if scenario is None or (measured is not None and scenario.mode == "missing"):
        return measured
    edits = {}
    for rule in scenario.overlap_rules:
        if _matches(rule, info, operation, ranks, size):
            for key in CopyOverlapRates.__dataclass_fields__:
                field = f"collective_{key}" if key.startswith("during_") else key
                if (rate := getattr(rule, field)) is not None:
                    edits[key] = rate
    return replace(measured or CopyOverlapRates(), **edits) if edits else measured


def compute_rates(
    source: Program,
    info: CommunicationInfo,
    tasks: tuple[TaskCost, ...],
) -> tuple[TaskCost, ...]:
    """Apply rate curves after pricing the measured standalone baselines.

    A size-filtered change must not alter interpolation outside its range.
    Materialize every actual size for affected routes, using the original
    curve for inherited rates. Replica reductions occupy one ordered slot
    with their scatter, so their compute rate applies to the complete slot.
    """
    from localmotion.simulator.indexing.timing import interpolate_cost

    from .overlap import all_routes

    scenario = info._timing_scenario
    if scenario is None:
        return tasks
    rules = [
        r
        for r in scenario.overlap_rules
        if r.compute is not None or r.collective_during_compute is not None
    ]
    if not rules:
        return tasks

    # Select by full tensor bytes, index the simulator by ring-equivalent traffic.
    edits: dict[tuple[str, int], dict[str, float]] = {}
    affected = set()
    for route in all_routes(source, info):
        values = edits.setdefault((route.timing_class, route.bytes), {})
        for rule in rules:
            if any(
                _matches(rule, info, req.operation, req.ranks, req.tensor_bytes)
                for req in route.requests
            ):
                if rule.compute is not None:
                    values["task_rate"] = rule.compute
                if rule.collective_during_compute is not None:
                    values["transfer_rate"] = rule.collective_during_compute
                affected.add(route.timing_class)

    def apply(task: TaskCost) -> TaskCost:
        classes = affected
        if scenario.mode == "missing":
            classes = affected.difference(
                cost.timing_class for cost in task.overlap_costs
            )
        if not classes:
            return task
        original = task.overlap_costs
        costs = [x for x in original if x.timing_class not in classes]
        for (name, size), rates in sorted(edits.items()):
            if name in classes:
                compute, transfer = interpolate_cost(original, name, size)
                costs.append(
                    TaskOverlapCost(
                        name,
                        size,
                        rates.get("task_rate", compute),
                        rates.get("transfer_rate", transfer),
                    )
                )
        return replace(task, overlap_costs=tuple(costs))

    return tuple(apply(t) for t in tasks)
