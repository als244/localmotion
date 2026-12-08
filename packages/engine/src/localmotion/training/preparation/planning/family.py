"""Plan the requested count families through the existing CPU planner and admission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache, partial
from types import MappingProxyType

from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.artifacts.pool_memory import PoolMemoryMeasurement
from localmotion.communication.info import CommunicationInfo
from localmotion.diagnostics.progress import event, phase
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.measurement.apply import apply_measurements
from localmotion.planning._record_cache import sharing_planning_records
from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.planning.plan import _plan_program, plan_program
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    TemplateUse,
    instantiate_template,
)
from localmotion.training.preparation.planning.alternatives import (
    ScheduleAlternatives,
    full_update,
    primary_operation,
    publish_schedules,
)
from localmotion.training.preparation.planning.coordination import coordinate_workers
from localmotion.training.preparation.planning.identity import (
    candidate_identity,
    execution_names,
    plan_identity,
    validate_measurement,
)
from localmotion.training.preparation.planning.records import (
    PlannedCandidate,
    PlanRejection,
    PreparedPlans,
    WorkerPlans,
)
from localmotion.training.preparation.planning.selection import select_family
from localmotion.training.preparation.planning.sharing import (
    representative_sources,
    representative_use,
)
from localmotion.training.preparation.planning.validation import (
    _collectives,
    _orderings,
)
from localmotion_client._records import integer
from localmotion_client.config.plan_candidates import OptimizerOrdering


@sharing_planning_records()
def plan_family(
    inventory: TemplateInventory,
    measured: Mapping[str, MeasuredProgram],
    communication: Mapping[str, CommunicationInfo],
    *,
    search_workers: int | None = None,
    search_options: SearchOptions | None = None,
    optimizer_ordering: OptimizerOrdering | None = None,
    data_orderings: Sequence[tuple[int, int]] | None = None,
    alternatives: ScheduleAlternatives | None = None,
    pool_memory: Mapping[int, PoolMemoryMeasurement] | None = None,
    max_plan_attempts: int = 16384,
    max_family_attempts: int = 4096,
    prior_rejections: Sequence[PlanRejection] = (),
    search_results: Mapping[str, Plan | PlanInfeasibleError | PlanSearchExhaustedError]
    | None = None,
    host_limit_bytes: int | None = None,
) -> PreparedPlans:
    """Admit all requested capabilities, preserving coverage after known failures.

    This never builds or measurements missing forms, lowers capacity, substitutes a
    simulation-only Plan, or constructs an execution worker. Saved measurements and
    communication evidence are required for the exact capture inventory.
    """
    integer(max_plan_attempts, "max_plan_attempts", minimum=1)
    integer(max_family_attempts, "max_family_attempts", minimum=1)
    if (
        measured.keys() != inventory.templates.keys()
        or communication.keys() != inventory.templates.keys()
    ):
        raise ValueError(
            "provide measurements and communication for exactly the capture inventory"
        )
    setup = inventory.layouts.setup
    ranks = set(range(setup.context.parallelism.world_size))
    if pool_memory is not None and pool_memory.keys() != ranks:
        raise ValueError("pool memory evidence must name every logical worker")
    for key in inventory.templates:
        validate_measurement(inventory, key, measured[key])
    representatives = representative_sources(measured, pool_memory, communication)
    candidates = [row for rows in inventory.families.values() for row in rows]
    allowed = None if data_orderings is None else set(data_orderings)
    traversals = [
        (
            candidate,
            tuple(
                order
                for order in _orderings(candidate)
                if allowed is None
                or order is None
                or (order.depth, order.breadth) in allowed
            ),
        )
        for candidate in candidates
    ]
    retained: dict[int, dict[str, Plan]] = {}
    retain_for: set[tuple[TemplateUse, StepDataOrdering | None]] = set()
    if alternatives is not None and alternatives.recomputation:
        primary = primary_operation(setup.config.operations)
        retain_for = {
            (representative_use(worker.main, representatives), order)
            for candidate, orderings in traversals
            if full_update(inventory, candidate, primary)
            for order in orderings
            for worker in candidate.workers.values()
            if worker.main.kind in ("step", "forward_backward")
        }
    attempts = len(
        {
            plan_identity(representative_use(use, representatives), ordering)
            for candidate, orderings in traversals
            for ordering in orderings
            for worker in candidate.workers.values()
            for use in (worker.main, worker.optimizer)
            if use is not None
        }
    )
    if attempts > max_plan_attempts:
        raise ValueError(
            f"planning expansion exceeds configured limit {max_plan_attempts}"
        )
    if search_results is not None:
        from localmotion.training.preparation.planning.requests import planning_requests

        if search_results.keys() != planning_requests(inventory)["requests"].keys():
            raise ValueError("CPU search results must cover exactly the Plan requests")
    configuration = setup.config.preparation.planning
    assert configuration.search is not None and configuration.workers is not None
    search = search_options or replace(
        SearchOptions.from_dict(configuration.search, "planning.search"),
        workers=configuration.workers,
    )
    if search_workers is not None:
        search = replace(search, workers=search_workers)
    rank_budgets = {
        rank: MemoryBudgets(
            int(setup.config.worker_memory(rank).device_gib * (1 << 30)),
            int(setup.config.worker_memory(rank).spill_gib * (1 << 30)),
        )
        for rank in ranks
    }
    plans: dict[int, dict[str, Plan]] = {rank: {} for rank in ranks}
    if setup.config.workers:
        budget_text = ", ".join(
            f"w{rank}={setup.config.worker_memory(rank).device_gib:g}/"
            f"{setup.config.worker_memory(rank).spill_gib:g} GiB"
            for rank in ranks
        )
    else:
        budget_text = (
            f"GPU {setup.config.memory.device_gib:g} GiB, "
            f"spill {setup.config.memory.spill_gib:g} GiB"
        )
    event(
        f"Search workers: {search.workers or 'Automatic'}; "
        f"logical workers: {len(ranks)}; "
        f"budgets: {budget_text}"
    )
    cached: dict[
        tuple[TemplateUse, str | None, int, MemoryBudgets],
        Plan | PlanInfeasibleError | PlanSearchExhaustedError,
    ] = {}
    reservations: dict[str, int] = {}
    if search_results is None:
        from localmotion.training.preparation.planning.requests import (
            PlanningRequest,
            planning_requests,
        )
        from localmotion.training.preparation.planning.reservations import (
            spill_reservations,
        )

        planning = planning_requests(inventory)
        requests = {
            key: PlanningRequest.from_dict(row)
            for key, row in planning["requests"].items()
        }
        reservations = spill_reservations(
            requests,
            planning["candidates"],
            planning["descriptions"],
            lambda use: instantiate_template(
                inventory.templates[use.template], use, measured[use.template].program
            ),
        )

    # Consecutive orderings use the same immutable microbatch expansion.
    @lru_cache(maxsize=1)
    def measured_input(use: TemplateUse) -> MeasuredProgram:
        source = measured[use.template]
        program = instantiate_template(
            inventory.templates[use.template], use, source.program
        )
        return apply_measurements(program, source.measurements)

    def materialize(
        use: TemplateUse, rank: int, ordering: StepDataOrdering | None
    ) -> str:
        order = ordering if use.kind in ("step", "forward_backward") else None
        template = inventory.templates[use.template]
        if rank != template.binding.logical_rank:
            raise ValueError("template use belongs to another logical worker")
        name = plan_identity(use, order)
        reserved = reservations.get(name, 0)
        budgets = rank_budgets[rank]
        use = representative_use(use, representatives)
        template = inventory.templates[use.template]
        key = (use, None if order is None else order.label, reserved, budgets)
        if key in cached:
            found = cached[key]
            if isinstance(found, Exception):
                raise found
            plans[rank][name] = found
            event(
                f"Worker {rank} · Share {use.kind} Plan "
                f"from worker {template.binding.logical_rank}"
            )
            return name
        try:
            if search_results is not None:
                searched = search_results[name]
                if isinstance(searched, Exception):
                    raise searched
                result = searched
            else:
                if reserved > budgets.spill_bytes:
                    raise PlanInfeasibleError(
                        f"the run's other operations keep {reserved} bytes of "
                        f"persistent spill; the budget is {budgets.spill_bytes}",
                        kind="spill_reservation",
                        required_bytes=reserved,
                        capacity_bytes=budgets.spill_bytes,
                    )
                with phase(f"Worker {rank} · {use.kind} · {use.count} microbatches"):
                    choices: dict[str, Plan] = {}
                    search_plan = (
                        partial(_plan_program, alternatives=choices)
                        if (use, order) in retain_for
                        else plan_program
                    )
                    result = search_plan(
                        measured_input(use),
                        memory_budgets=budgets,
                        communication_info=communication[use.template],
                        pool_memory=None
                        if pool_memory is None
                        else pool_memory[template.binding.logical_rank],
                        search_options=search,
                        ordering=order,
                        optimizer_ordering=optimizer_ordering
                        if use.kind == "step"
                        else "stage_interleaved",
                        reserved_spill_bytes=reserved,
                    )
                    if choices:
                        retained[id(result)] = choices
        except (PlanInfeasibleError, PlanSearchExhaustedError) as error:
            cached[key] = error
            raise
        if result.simulation_only_reasons:
            raise ValueError(
                "prepared Plan lacks physical admission: "
                + "; ".join(result.simulation_only_reasons)
            )
        plans[rank][name] = result
        cached[key] = result
        return name

    admitted, rejected = [], list(prior_rejections)
    total = sum(len(orderings) for _, orderings in traversals)
    index = 0
    for candidate, orderings in traversals:
        shape = candidate.layout.candidate
        operation = candidate.layout.operation
        for ordering in orderings:
            index += 1
            label = None if ordering is None else ordering.label
            identity = candidate_identity(candidate, ordering)
            size = setup.config.preparation.cases[shape.case].microbatch_size
            operation_title = operation.operation.replace("_", " ").capitalize()
            title = (
                f"Layout {index}/{total} · {operation_title} · "
                f"Batch {shape.batch + 1}, case {shape.case + 1} · "
                f"Microbatch {size:,} x {shape.count}"
            )
            with phase(title) as outcome:
                if ordering is not None:
                    event(
                        f"Ordering: {ordering.depth} passes x "
                        f"{ordering.breadth} microbatches; "
                        f"paired terminal: {ordering.pair_loss}; "
                        f"reverse backward: {ordering.reverse_breadth}"
                    )
                try:
                    workers = {
                        rank: WorkerPlans(
                            materialize(worker.main, rank, ordering),
                            None
                            if worker.optimizer is None
                            else materialize(worker.optimizer, rank, None),
                        )
                        for rank, worker in sorted(candidate.workers.items())
                    }
                    workers = coordinate_workers(
                        workers, plans, execution_names(candidate, ordering)
                    )
                    _collectives(workers, plans)
                except (PlanInfeasibleError, PlanSearchExhaustedError) as error:
                    outcome.rejected = True
                    event(f"Reason: {error}")
                    rejected.append(
                        PlanRejection(
                            identity,
                            operation,
                            shape.batch,
                            shape.case,
                            shape.count,
                            label,
                            "planning",
                            str(error),
                            isinstance(error, PlanSearchExhaustedError),
                        )
                    )
                    continue
                duration = max(
                    plans[rank][worker.main].timeline.makespan_ns / 1e9
                    for rank, worker in workers.items()
                )
                event(f"Estimated {operation.operation} time: {duration:.3f}s")
                admitted.append(
                    PlannedCandidate(
                        identity,
                        candidate,
                        ordering,
                        MappingProxyType(workers),
                        duration,
                    )
                )
    with phase("Select jointly compatible Plans"):
        prepared = select_family(
            inventory,
            admitted,
            plans,
            rejected,
            max_family_attempts=max_family_attempts,
            host_limit_bytes=host_limit_bytes,
        )
        event(
            f"Retained {sum(map(len, prepared.families.values()))} layout/orderings, "
            f"{sum(map(len, prepared.plans.values()))} worker Plans; "
            f"rejected {len(prepared.rejected)} candidates"
        )
        for rank, memory in sorted(prepared.memory.items()):
            event(
                f"Worker {rank} shared layout: "
                f"GPU {memory.execution_bytes / (1 << 30):.2f} GiB; "
                f"spill {memory.spill_bytes / (1 << 30):.2f} GiB"
            )
    if alternatives is not None:
        publish_schedules(
            alternatives,
            prepared,
            admitted,
            plans,
            retained,
            rejected,
            max_family_attempts=max_family_attempts,
            host_limit_bytes=host_limit_bytes,
        )
    return prepared
