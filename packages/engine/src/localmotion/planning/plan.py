"""CPU scheduling and simulation, independent of stores and execution pools."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.artifacts.pool_memory import PoolMemoryMeasurement
from localmotion.communication import CommunicationInfo
from localmotion.communication.memory import communication_overhead
from localmotion.errors import PlanInfeasibleError
from localmotion_client.config.plan_candidates import OptimizerOrdering

from .admission.program import caller_output_aliases, program_admission
from .costs import simulation_inputs
from .training.bind import bind_training
from .training.optimizer_shards import local_optimizer_shards
from .training.publications import elide_weight_gathers

if TYPE_CHECKING:
    from localmotion.planning.memory_search.algorithm import SearchOptions
    from localmotion.planning.memory_search.result import ProgramPlanResult
    from localmotion.step.ordering import StepDataOrdering


def plan_program(
    program: MeasuredProgram,
    *,
    memory_budgets: MemoryBudgets,
    communication_info: CommunicationInfo,
    pool_memory: PoolMemoryMeasurement | None = None,
    search_options: SearchOptions | None = None,
    ordering: StepDataOrdering | None = None,
    optimizer_ordering: OptimizerOrdering | None = None,
    reserved_spill_bytes: int = 0,
) -> Plan:
    """Choose a Plan for a measured Program within memory budgets.

    The search chooses each stage's save or recompute form, where each object
    resides and when it moves, and then places every allocation in a fixed
    device layout when the memory evidence allows. It runs on the CPU: no
    compilation, measurement, GPU or pools.

    Parameters
    ----------
    program : MeasuredProgram
        The Program and its measurements, from `apply_measurements`.
    memory_budgets : MemoryBudgets
        The worker's budgets. The device budget covers the fixed overhead as
        well as the execution pool.
    communication_info : CommunicationInfo
        Transfer and collective costs.
    pool_memory : PoolMemoryMeasurement, optional
        Measured spill pool memory for each of the Program's logical ranks,
        at the spill budget's capacity. It caps the device budget at the
        memory observed available, and adds the pool's process memory to the
        fixed overhead.
    search_options : SearchOptions, optional
        Search settings. By default ``SearchOptions()``.
    ordering : StepDataOrdering, optional
        Traversal of a training Program's examples. By default depth-first.
    optimizer_ordering : str, optional
        ``"stage_interleaved"`` updates after the last contributing gradient
        write and old-weight read. ``"stage_delayed"`` lets the gradient
        reductions overlap the next backward stage before the local update.
        ``"tail"`` updates after the whole backward. Integrated steps default
        to ``"stage_delayed"`` on multiple ranks and ``"stage_interleaved"``
        on one rank.
    reserved_spill_bytes : int, default 0
        Spill held for persistent state the other operations of its run keep
        while this Plan runs, which it does not hold itself: the search plans
        within the spill budget less this.

    Returns
    -------
    Plan
        The chosen Plan.

    Raises
    ------
    PlanInfeasibleError
        If no schedule or layout fits the budgets, the fixed overhead alone
        exceeds the device budget, or ``ordering`` breaks the Program's
        ordering constraints.
    PlanSearchExhaustedError
        If the bounded search stops without a Plan or a proof that none
        exists.
    TypeError
        If ``program`` is not a `MeasuredProgram`, or ``search_options`` or
        ``ordering`` has another type.
    ValueError
        If ``ordering`` is given for a Program without training examples,
        ``pool_memory`` differs from the budgets, ranks, device or spill
        backend, or ``reserved_spill_bytes`` is not an int from 0 to the spill
        budget.
    """
    return _plan_program(
        program,
        memory_budgets=memory_budgets,
        communication_info=communication_info,
        pool_memory=pool_memory,
        search_options=search_options,
        ordering=ordering,
        optimizer_ordering=optimizer_ordering,
        reserved_spill_bytes=reserved_spill_bytes,
    )


def _plan_program(
    program: MeasuredProgram,
    *,
    memory_budgets: MemoryBudgets,
    communication_info: CommunicationInfo,
    pool_memory: PoolMemoryMeasurement | None = None,
    search_options: SearchOptions | None = None,
    ordering: StepDataOrdering | None = None,
    optimizer_ordering: OptimizerOrdering | None = None,
    reserved_spill_bytes: int = 0,
    alternatives: dict[str, Plan] | None = None,
) -> Plan:
    """Admit the winner and, on request, the other resolved graph-pair choices."""
    from localmotion.planning.memory_search.algorithm import SearchOptions

    if not isinstance(program, MeasuredProgram):
        raise TypeError(
            "plan_program requires a MeasuredProgram; call apply_measurements first"
        )
    if search_options is not None and not isinstance(search_options, SearchOptions):
        raise TypeError("search_options must be SearchOptions")
    options = search_options or SearchOptions()

    def bound(accumulate: bool, choices: dict[str, Plan] | None) -> Plan:
        traversal = bind_training(
            program.program,
            ordering,
            accumulate=accumulate,
            optimizer_ordering=optimizer_ordering,
        )
        resolved = elide_weight_gathers(replace(program, program=traversal))
        return _plan_bound(
            local_optimizer_shards(resolved),
            memory_budgets=memory_budgets,
            communication_info=communication_info,
            pool_memory=pool_memory,
            options=options,
            reserved_spill_bytes=reserved_spill_bytes,
            alternatives=choices,
        )

    if program.program.bindings.get("kind") != "forward_backward":
        return bound(False, alternatives)
    from .modes import bundle_gradient_modes

    fresh: dict[str, Plan] = {}
    accumulated: dict[str, Plan] = {}
    first = bound(False, fresh if alternatives is not None else None)
    later = bound(True, accumulated if alternatives is not None else None)
    winner = bundle_gradient_modes(first, later)
    if alternatives is not None:
        for name in sorted(fresh.keys() & accumulated.keys()):
            if fresh[name] is first and accumulated[name] is later:
                alternatives[name] = winner
            else:
                with suppress(PlanInfeasibleError):
                    alternatives[name] = bundle_gradient_modes(
                        fresh[name], accumulated[name]
                    )
    return winner


def _plan_bound(
    program: MeasuredProgram,
    *,
    memory_budgets: MemoryBudgets,
    communication_info: CommunicationInfo,
    options: SearchOptions,
    pool_memory: PoolMemoryMeasurement | None = None,
    reserved_spill_bytes: int = 0,
    alternatives: dict[str, Plan] | None = None,
) -> Plan:
    costed, config = simulation_inputs(
        program, memory_budgets, communication_info, pool_memory, reserved_spill_bytes
    )
    facts = program_admission(
        program,
        costed,
        (
            memory_budgets.execution_bytes
            if pool_memory is None
            else min(memory_budgets.execution_bytes, pool_memory.physical_limit_bytes)
        )
        - program.fixed_device_bytes
        - (0 if pool_memory is None else pool_memory.process_reservation_bytes)
        - communication_overhead(program.program, communication_info)[0],
        communication_info,
    )
    algorithm = options.resolved_algorithm
    search = (
        partial(algorithm, keep_resolutions=True)
        if alternatives is not None
        else algorithm
    )
    result = search(
        costed,
        initial_residency=program.program.initial_residency,
        final_residency=program.program.final_residency,
        config=config,
        generic=options.generic,
        workers=options.workers,
        # Executor uses the certified fixed layout, not the dynamic allocator's
        # first-fit placement. Requiring both can reject a layout that fits:
        # the dynamic replay fragments ranges before fixed placement is tried.
        # Search still places every candidate; certification below proves the
        # selected offsets and their completion/reuse dependencies.
        admission=None,
        placement=facts,
    )

    def admit(choice: ProgramPlanResult) -> Plan:
        layout = None
        timeline = choice.simulation
        if facts is not None:
            from localmotion.planning.memory_search.admission.layout import (
                FixedLayoutInfeasibleError,
                build_fixed_layout_admission,
            )

            try:
                certified = build_fixed_layout_admission(
                    choice, facts, dynamic_alias_group_ids=caller_output_aliases(costed)
                )
            except FixedLayoutInfeasibleError as error:
                raise PlanInfeasibleError(
                    str(error),
                    kind="physical_layout",
                    required_bytes=error.required_bytes,
                    capacity_bytes=error.capacity_bytes,
                ) from error
            layout, timeline = certified.layout, certified.simulation
        return Plan(
            program,
            memory_budgets,
            communication_info,
            choice.schedule,
            choice.selections,
            timeline,
            choice.diagnostics,
            costed,
            layout,
            facts,
            pool_memory=pool_memory,
            reserved_spill_bytes=reserved_spill_bytes,
        )

    winner = admit(result)
    if options.trace_directory is not None:
        options.resolved_algorithm.record_trace(
            result, options=options, placement=facts
        )
    if alternatives is not None and facts is not None:
        from .plan_store.resolutions import resolution_labels

        for name, other in resolution_labels(result).items():
            if other.selection_id == result.diagnostics.selected_selection_id:
                alternatives[name] = winner
                continue
            choice = replace(
                result,
                schedule=other.schedule,
                selections=other.selections,
                simulation=other.simulation,
                resident_slice=other.resident_slice,
                resolutions=(),
                diagnostics=replace(
                    result.diagnostics,
                    selected_candidate_id=other.candidate_id,
                    selected_selection_id=other.selection_id,
                    selected_makespan_ns=other.simulation.makespan_ns,
                ),
            )
            with suppress(PlanInfeasibleError):
                alternatives[name] = admit(choice)
    return winner
