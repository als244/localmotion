"""Shared stream setup and physical reservations for admitted invocation paths."""

from collections.abc import Mapping, Sequence

import torch

from localmotion.artifacts.plan import Plan
from localmotion.execution.distributed.storage import pipelined_fetches
from localmotion.ir import MemoryActionKind
from localmotion.planning.worker_memory import (
    communicator_reservation,
    external_baseline,
    pool_process_reservation,
)
from localmotion.pytorch.resource_streams import ResourceStreams
from localmotion.runtime.bootstrap import installed_runtime
from localmotion.runtime.budget import seal_worker_budget


def worker_external_baseline(plans: Sequence[Plan]) -> int:
    """The same process-external floor used by shared CPU admission."""
    return external_baseline(plans)


def worker_headroom(plans: Sequence[Plan], requested: int | None) -> int:
    reservations = [
        p.measured_program.metadata.get("external_headroom_bytes") for p in plans
    ]
    reserved = max(value if value is not None else 512 << 20 for value in reservations)
    if requested is None:
        requested = reserved
    elif all(value is not None for value in reservations) and requested > reserved:
        raise ValueError(
            "Executor external_headroom_bytes exceeds the Plan reservation; "
            "replan with measurements that include the requested headroom"
        )
    return requested + communicator_reservation(plans) + pool_process_reservation(plans)


def plan_inventory(plan: Plan, additional: Mapping[str, Plan]) -> dict[str, Plan]:
    plans = {"default": plan, **{f"named.{name}": p for name, p in additional.items()}}
    if plan._accumulation_plan is not None:
        plans["accumulate"] = plan._accumulation_plan
    for name, other in additional.items():
        if other._accumulation_plan is not None:
            plans[f"named.{name}.accumulate"] = other._accumulation_plan
    return plans


def worker_streams(plans: Sequence[Plan], device: int) -> ResourceStreams:
    selected = [
        (task, plan)
        for plan in plans
        for task in plan._costed_program.selected_tasks(plan.selections)
    ]
    streams = ResourceStreams(
        torch.device("cuda", device), (task.resource for task, _ in selected)
    )
    streams.initialize_blas(
        task.resource
        for task, plan in selected
        if task.measurement_id in plan.program.executables
    )
    return streams


def _copy_events(plan: Plan) -> int:
    """Each split fetch retains a copy-to-collective event until ready."""
    aliases = pipelined_fetches(plan)
    if not aliases:
        return 0
    return sum(
        r.location.value == "device" and r.alias_group_id in aliases
        for r in plan.schedule.initial_residency
    ) + sum(
        a.kind == MemoryActionKind.FETCH and a.alias_group_id in aliases
        for a in plan.schedule.actions
    )


def seal_paths(plans: Sequence[Plan]) -> None:
    installed = installed_runtime()
    assert installed is not None
    layouts = [plan.memory_layout for plan in plans]
    assert all(layout is not None for layout in layouts)
    seal_worker_budget(
        installed,
        selected_task_count=sum(
            len(p._costed_program.selected_tasks(p.selections)) for p in plans
        ),
        initial_transfer_count=sum(
            r.location.value == "device"
            for p in plans
            for r in p.schedule.initial_residency
        ),
        copy_event_count=sum(_copy_events(p) for p in plans),
        scheduled_transfer_count=sum(
            a.kind in {MemoryActionKind.FETCH, MemoryActionKind.EVICT}
            for p in plans
            for a in p.schedule.actions
        ),
        fixed_lifetime_count=sum(
            len(layout.placements) for layout in layouts if layout is not None
        ),
        dynamic_lifetime_count=sum(
            len(layout.dynamic_lifetimes) for layout in layouts if layout is not None
        ),
        task_allocation_count=sum(
            len(layout.task_allocation_leases)
            for layout in layouts
            if layout is not None
        ),
    )
