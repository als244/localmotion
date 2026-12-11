"""Advance first-use fetches into earlier compute when their fixed layout fits."""

from __future__ import annotations

from dataclasses import replace

from localmotion.ir import MemoryActionKind, MemoryLocation, MemorySchedule
from localmotion.planning.admission.program import caller_output_aliases
from localmotion.planning.memory_search.admission import AdmissionFacts
from localmotion.planning.memory_search.admission.layout.build import (
    build_fixed_layout_admission,
)
from localmotion.planning.memory_search.admission.layout.model import (
    FixedLayoutInfeasibleError,
)
from localmotion.planning.memory_search.admission.setup import build_admission_setup
from localmotion.planning.memory_search.diagnostics import (
    INCUMBENT_CANDIDATE_ID,
    CandidateDiagnostic,
)
from localmotion.planning.memory_search.result import ProgramPlanResult
from localmotion.simulator import SimulationInfeasibleError, SimulationResult
from localmotion.simulator.indexing import simulate_program

PREFETCH_SUFFIX = "+first-use-prefetch"


def _late_fetches(
    schedule: MemorySchedule, timeline: SimulationResult, positions: dict[str, int]
) -> list[list[int]]:
    """Group first copies which finish during the next task's input wait."""
    intervals = timeline.task_intervals
    transfers = {
        (transfer.trigger_task_id, transfer.alias_group_id): transfer.end_ns
        for transfer in timeline.transfer_intervals
        if transfer.kind == MemoryActionKind.FETCH
    }
    initial = {
        entry.alias_group_id
        for entry in schedule.initial_residency
        if entry.location == MemoryLocation.SPILL
    }
    groups: dict[int, list[int]] = {}
    for ordinal, action in enumerate(schedule.actions):
        if action.alias_group_id not in initial:
            continue
        # Moving later fetches could cross a write, eviction or earlier fetch.
        initial.remove(action.alias_group_id)
        boundary = positions[action.trigger_task_id]
        if (
            action.kind != MemoryActionKind.FETCH
            or boundary == 0
            or boundary + 1 == len(intervals)
        ):
            continue
        next_task = intervals[boundary + 1]
        end = transfers.get((action.trigger_task_id, action.alias_group_id))
        if (
            end is not None
            and "input-residency" in next_task.stall_reasons
            and intervals[boundary].end_ns < end <= next_task.start_ns
        ):
            groups.setdefault(boundary, []).append(ordinal)
    return list(groups.values())


def advance_first_use(
    result: ProgramPlanResult, facts: AdmissionFacts, trials: int
) -> ProgramPlanResult:
    """Keep a strictly faster certified schedule within a bounded search."""
    diag = result.diagnostics
    if diag.selected_candidate_id == INCUMBENT_CANDIDATE_ID:
        return result
    schedule = result.schedule
    tasks = [task.task_id for task in result.simulation.task_intervals]
    positions = {task: index for index, task in enumerate(tasks)}
    if not _late_fetches(schedule, result.simulation, positions):
        return result

    outputs = caller_output_aliases(result.program)
    setup = build_admission_setup(
        result.program, result.selections, result.simulation_config, facts
    )
    try:
        base = build_fixed_layout_admission(
            result, facts, dynamic_alias_group_ids=outputs, setup=setup
        )
    except (SimulationInfeasibleError, FixedLayoutInfeasibleError):
        # Leave the original outcome to the planner's normal admission path.
        return result
    if base.simulation.capacity_violation_count:
        return result
    groups = _late_fetches(schedule, base.simulation, positions)
    best = result
    best_time = base.simulation.makespan_ns
    accepted: set[int] = set()
    attempts = placements = admitted = 0
    # Try all implicated boundaries together. If that costs space or time,
    # split the range so a tight stage does not veto the other advances.
    pending = [(0, len(groups))] if groups else []
    while pending and attempts < trials:
        start, stop = pending.pop()
        moved = accepted.union(*(groups[i] for i in range(start, stop)))
        actions = [
            replace(
                action, trigger_task_id=tasks[positions[action.trigger_task_id] - 1]
            )
            if i in moved
            else action
            for i, action in enumerate(schedule.actions)
        ]
        # Stable sort retains established FIFO order at a shared boundary.
        actions.sort(key=lambda action: positions[action.trigger_task_id])
        proposal = replace(schedule, actions=tuple(actions))
        attempts += 1
        try:
            logical = simulate_program(
                result.program,
                proposal,
                selections=result.selections,
                config=result.simulation_config,
            )
            if not logical.capacity_violation_count:
                placements += 1
                candidate = replace(result, schedule=proposal, simulation=logical)
                placed = build_fixed_layout_admission(
                    candidate, facts, dynamic_alias_group_ids=outputs, setup=setup
                )
                if not placed.simulation.capacity_violation_count:
                    admitted += 1
                    if placed.simulation.makespan_ns < best_time:
                        best, best_time, accepted = (
                            candidate,
                            placed.simulation.makespan_ns,
                            moved,
                        )
                        continue
        except (SimulationInfeasibleError, FixedLayoutInfeasibleError):
            pass
        if stop - start > 1:
            middle = (start + stop) // 2
            pending.extend(((middle, stop), (start, middle)))

    if best is result:
        return result
    name = diag.selected_candidate_id + PREFETCH_SUFFIX
    row = CandidateDiagnostic(
        name,
        diag.selected_selection_id,
        "valid",
        best_time,
        placements_attempted=placements,
        placements_admitted=admitted,
        schedule_digest=best.schedule.digest,
    )
    parents = tuple(
        replace(
            parent,
            selected_candidate_id=name,
            selected_makespan_ns=best_time,
            candidate_evaluations=(*parent.candidate_evaluations, row),
        )
        if parent.selection_id == diag.selected_selection_id
        else parent
        for parent in diag.resolved_programs
    )
    return replace(
        best,
        diagnostics=replace(
            diag,
            selected_candidate_id=name,
            selected_makespan_ns=best_time,
            resolved_programs=parents,
        ),
        resolutions=tuple(
            replace(
                item,
                candidate_id=name,
                schedule=best.schedule,
                simulation=best.simulation,
            )
            if item.selection_id == diag.selected_selection_id
            else item
            for item in result.resolutions
        ),
    )
