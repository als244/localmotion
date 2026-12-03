"""Admit complete training families for individual full-update schedules."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace

from localmotion.artifacts.plan import Plan
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.planning.coordination import coordinate_plans
from localmotion.training.preparation.capture.templates import (
    TemplateCandidate,
    TemplateInventory,
)
from localmotion_client.protocol.operations import OperationKey

from .identity import plan_identity
from .records import PlannedCandidate, PlanRejection, PreparedPlans
from .selection import select_family
from .validation import _collectives


@dataclass(frozen=True)
class ScheduleAlternatives:
    recomputation: bool
    data_ordering: bool
    publish: Callable[[PreparedPlans, str | None], None]


def primary_operation(operations: Sequence[OperationKey]) -> OperationKey:
    return next(
        key
        for kind in ("step", "forward_backward", "forward")
        for key in operations
        if key.operation == kind
    )


def full_update(
    inventory: TemplateInventory, source: TemplateCandidate, primary: OperationKey
) -> bool:
    layout = source.layout
    geometry = layout.candidate
    setup = inventory.layouts.setup
    if layout.operation != primary or geometry.batch != 0:
        return False
    if geometry.fills_global_batch is not None:
        return geometry.fills_global_batch
    capacities = geometry.schedule.capacities(setup.context.schema)
    return all(
        setup.config.batches[0].limits[key] == value
        for key, value in capacities.items()
    )


def _identity(plans: Mapping[int, Plan]) -> Hashable:
    return tuple(
        (
            rank,
            plan.schedule.digest,
            plan.selections,
            None
            if plan._accumulation_plan is None
            else (
                plan._accumulation_plan.schedule.digest,
                plan._accumulation_plan.selections,
            ),
        )
        for rank, plan in sorted(plans.items())
    )


def publish_schedules(
    requested: ScheduleAlternatives,
    prepared: PreparedPlans,
    candidates: Sequence[PlannedCandidate],
    plans: Mapping[int, Mapping[str, Plan]],
    resolutions: Mapping[int, Mapping[str, Plan]],
    rejected: Sequence[PlanRejection],
    *,
    max_family_attempts: int,
    host_limit_bytes: int | None,
) -> None:
    inventory = prepared.inventory
    primary = primary_operation(inventory.layouts.setup.config.operations)
    selected = [
        row
        for row in prepared.families[primary]
        if full_update(inventory, row.source, primary)
    ]
    if not selected:
        return
    winner = min(
        selected,
        key=lambda row: (row.duration_seconds + _optimizer_seconds(row, plans), row.id),
    )
    full = [row for row in candidates if full_update(inventory, row.source, primary)]
    if not requested.data_ordering:
        selected_ids = {r.id for r in selected}
        full = [row for row in full if row.id in selected_ids]
    other_operations = [
        row for row in candidates if row.operation != primary or row.batch != 0
    ]
    for row in full:
        baseline = {
            rank: plans[rank][worker.main] for rank, worker in row.workers.items()
        }
        seen = {_identity(baseline)} if row.id == winner.id else set()
        choices = {}
        if requested.recomputation:
            for rank, worker in row.source.workers.items():
                order = (
                    row.ordering
                    if worker.main.kind in ("step", "forward_backward")
                    else None
                )
                raw = plans[rank][plan_identity(worker.main, order)]
                if any(
                    len(group.options) > 1
                    for group in raw.program.task_alternative_groups
                ):
                    choices[rank] = resolutions.get(id(raw), {})
        labels = (
            sorted(set.intersection(*(set(group) for group in choices.values())))
            if choices
            else []
        )
        for label in (None, *labels):
            try:
                paths = (
                    baseline
                    if label is None
                    else coordinate_plans(
                        {
                            rank: choices[rank][label] if rank in choices else base
                            for rank, base in baseline.items()
                        }
                    )
                )
                identity = _identity(paths)
                if identity in seen:
                    continue
                seen.add(identity)
                members = {
                    rank: {**members, row.workers[rank].main: paths[rank]}
                    for rank, members in plans.items()
                }
                _collectives(row.workers, members)
                target_rows = [
                    replace(
                        candidate,
                        duration_seconds=max(
                            members[rank][worker.main].timeline.makespan_ns / 1e9
                            for rank, worker in candidate.workers.items()
                        ),
                    )
                    for candidate in (*other_operations, row)
                ]
                alternative = select_family(
                    inventory,
                    target_rows,
                    members,
                    rejected,
                    max_family_attempts=max_family_attempts,
                    host_limit_bytes=host_limit_bytes,
                )
            except (PlanInfeasibleError, PlanSearchExhaustedError):
                continue
            requested.publish(alternative, label)


def _optimizer_seconds(
    row: PlannedCandidate, plans: Mapping[int, Mapping[str, Plan]]
) -> float:
    return max(
        (
            plans[rank][worker.optimizer].timeline.makespan_ns / 1e9
            for rank, worker in row.workers.items()
            if worker.optimizer is not None
        ),
        default=0.0,
    )
