"""Admit submitted schedules using retained measurements and existing rechecks."""

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from localmotion.artifacts._values import plain
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.communication.info import CommunicationInfo
from localmotion.measurement.apply import apply_measurements
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.cost_evidence import (
    communication_edits,
    measurement_edits,
)
from localmotion.training.preparation.capture.templates import TemplateInventory
from localmotion.training.preparation.offline.plans import LocalPlans
from localmotion.training.preparation.planning.identity import (
    candidate_identity,
    plan_identity,
    validate_measurement,
)
from localmotion.training.preparation.planning.records import (
    PlannedCandidate,
    PreparedPlans,
    WorkerPlans,
)
from localmotion.training.preparation.planning.requests import (
    PlanningRequest,
    planning_requests,
)
from localmotion.training.preparation.planning.selection import select_family
from localmotion.training.preparation.planning.sharing import plan_sources
from localmotion.training.preparation.planning.validation import (
    _collectives,
    _orderings,
)


def reconcile_local_plans(
    submitted: LocalPlans,
    root: Path,
    inventory: TemplateInventory,
) -> tuple[TrainingBundle, Mapping[str, Any]]:
    """The caller authenticates/stages a completed preparation before this call.

    No client executable bytes are loaded. Original captures supply all executable
    payloads. The returned bundle still requires service admission, including CPU
    re-derivation of every distinct proposed Program and schedule, before use.
    This never invokes build/measure, per-Plan search, or a workload factory.
    """
    config = inventory.layouts.setup.config
    if submitted.config.with_run_options(config.execution) != config:
        raise ValueError("local Plans differ from the resolved configuration")
    exported = planning_requests(inventory)
    candidates = exported["candidates"]
    if not set(submitted.candidates) <= candidates.keys():
        raise ValueError("local Plans contain unprepared candidates")
    needed = {
        key for candidate in submitted.candidates for key in candidates[candidate]
    }
    if needed != submitted.plans.keys():
        raise ValueError("local Plans must contain exactly their selected dependencies")
    requests = {
        key: PlanningRequest.from_dict(exported["requests"][key]) for key in needed
    }
    templates = {request.use.template for request in requests.values()}
    if not templates <= submitted.measurements.keys() <= inventory.templates.keys():
        raise ValueError("local Plans must contain their exported source measurements")
    sources, communication, edits = {}, {}, {}
    payloads: dict[str, bytes] = {}
    for key in submitted.measurements:
        original = MeasuredProgram.load(root / "calibrated" / f"{key}.lm")
        validate_measurement(inventory, key, original)
        edits[key] = {
            "tasks": measurement_edits(
                original.measurements, submitted.measurements[key]
            ),
            "communication": {},
        }
        sources[key] = apply_measurements(original.program, submitted.measurements[key])
        communication[key] = CommunicationInfo.load(
            root / "communication" / f"{key}.lm"
        )
        payloads.update(original._archive_payloads())
    plans: dict[int, dict[str, Plan]] = {}
    decoded: dict[int, Plan] = {}
    seen_communication: dict[str, CommunicationInfo] = {}
    for name, request in requests.items():
        key = request.use.template
        value = submitted.plans[name]
        if id(value) not in decoded:
            decoded[id(value)] = Plan.from_dict(plain(value), payloads=payloads)
        plan = decoded[id(value)]
        if plan.pool_memory is not None:
            raise ValueError("local Plans require the exported pool memory policy")
        if (
            key in seen_communication
            and seen_communication[key] != plan.communication_info
        ):
            raise ValueError("local Plans disagree on edited communication costs")
        seen_communication[key] = plan.communication_info
        edits[key]["communication"] = communication_edits(
            communication[key], plan.communication_info
        )
        plans.setdefault(request.rank, {})[name] = plan
    if submitted.measurements.keys() != templates | plan_sources(plans):
        raise ValueError("local Plans must contain exactly their source measurements")
    prepared = admit_schedules(inventory, submitted.candidates, plans)
    # The bundle contains only selected captures; the measured export continues
    # to retain every original candidate and its original numeric evidence.
    needed_sources = {
        use.template
        for family in prepared.families.values()
        for row in family
        for worker in row.source.workers.values()
        for use in (worker.main, worker.optimizer)
        if use is not None
    } | plan_sources(prepared.plans)
    from localmotion.training.preparation.artifacts.manifest import manifest

    bundle = TrainingBundle(
        submitted.config,
        {key: sources[key] for key in needed_sources},
        prepared.plans,
        manifest(prepared),
    )
    return bundle, {key: value for key, value in edits.items() if any(value.values())}


def admit_schedules(
    inventory: TemplateInventory,
    candidates: Collection[str],
    plans: Mapping[int, Mapping[str, Plan]],
) -> PreparedPlans:
    """Check collectives, coverage and joint memory for already searched Plans."""
    rows = []
    for family in inventory.families.values():
        for candidate in family:
            for ordering in _orderings(candidate):
                key = candidate_identity(candidate, ordering)
                if key not in candidates:
                    continue
                workers = {
                    rank: WorkerPlans(
                        plan_identity(worker.main, ordering),
                        None
                        if worker.optimizer is None
                        else plan_identity(worker.optimizer, None),
                    )
                    for rank, worker in candidate.workers.items()
                }
                _collectives(workers, plans)
                rows.append(
                    PlannedCandidate(
                        key,
                        candidate,
                        ordering,
                        workers,
                        max(
                            plans[rank][worker.main].timeline.makespan_ns / 1e9
                            for rank, worker in workers.items()
                        ),
                    )
                )
    return select_family(inventory, rows, plans, (), max_family_attempts=4096)
