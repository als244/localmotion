"""Admit a common logical schedule without sharing target-specific GPU code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from localmotion.artifacts.plan import Plan
from localmotion.artifacts.tensors import registration_name
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.ir.program import (
    LocalMotionProgram,
    ObjectRole,
    ObjectSpec,
    Persistence,
)
from localmotion.ir.schedule import MemorySchedule, ResidencySpec
from localmotion.ir.validation import ValidationError
from localmotion.planning.admission.program import caller_output_aliases
from localmotion.planning.collectives import collective_sequence, first_difference
from localmotion.planning.costs import simulation_inputs
from localmotion.planning.memory_search.admission.layout import (
    FixedLayoutInfeasibleError,
    build_fixed_layout_admission,
)
from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.planning.memory_search.diagnostics import (
    INCUMBENT_CANDIDATE_ID,
    IncumbentDiagnostic,
    PlanningDiagnostics,
    ResolvedProgramDiagnostics,
    TaskAlternativeChoiceDiagnostic,
)
from localmotion.planning.memory_search.result import ProgramPlanResult
from localmotion.planning.modes import bundle_gradient_modes
from localmotion.simulator import SimulationInfeasibleError, simulate


def _difference(plans: Mapping[int, Plan]) -> str | None:
    for accumulated in (False, True):
        paths = [
            plan._accumulation_plan if accumulated else plan
            for _, plan in sorted(plans.items())
        ]
        if all(path is None for path in paths):
            continue
        if any(path is None for path in paths):
            raise ValueError("workers disagree on gradient accumulation paths")
        difference = first_difference(
            "accumulation" if accumulated else "main",
            [collective_sequence(path) for path in paths if path is not None],
        )
        if difference is not None:
            return difference
    return None


def coordinate_plans(plans: Mapping[int, Plan]) -> dict[int, Plan]:
    """Keep agreeing Plans or select one schedule admitted on every worker.

    Independent searches supply candidate schedules, not permission to issue
    different collectives. When their issue orders differ, try each distinct
    answer on every worker's original program, measured costs and capacity.
    Retention/recomputation and transfer boundaries travel together. Kernels,
    profiles, allocation evidence and physical layouts never cross targets.

    This bounded search can decline; it does not prove that no common schedule
    exists. Opaque provider collective contracts remain the caller's obligation.
    """
    if not plans:
        raise ValueError("provide at least one worker Plan")
    difference = _difference(plans)
    if difference is None:
        return dict(plans)
    best: dict[int, Plan] | None = None
    best_duration: int | None = None
    seen = set()
    failures = []
    for rank, source in sorted(plans.items()):
        identity = tuple(
            (path.schedule.digest, path.selections)
            for path in (source, source._accumulation_plan)
            if path is not None
        )
        if identity in seen:
            continue
        seen.add(identity)
        try:
            candidate = {
                worker: _replay_modes(target, source, rank)
                for worker, target in sorted(plans.items())
            }
            mismatch = _difference(candidate)
            if mismatch is not None:
                raise PlanInfeasibleError(mismatch, kind="prepared_collective_order")
        except (
            PlanInfeasibleError,
            SimulationInfeasibleError,
            FixedLayoutInfeasibleError,
            ValidationError,
        ) as error:
            failures.append(f"Worker {rank}'s schedule: {error}")
            continue
        duration = max(
            path.timeline.makespan_ns
            for plan in candidate.values()
            for path in (plan, plan._accumulation_plan)
            if path is not None
        )
        if best_duration is None or duration < best_duration:
            best, best_duration = candidate, duration
    if best is None:
        raise PlanSearchExhaustedError(
            "no searched schedule admitted on every cooperating worker; " + difference,
            diagnostics=tuple(failures),
        )
    return best


def _replay_modes(target: Plan, source: Plan, rank: int) -> Plan:
    fresh = _replay(target, source, rank)
    if target._accumulation_plan is None:
        return fresh
    assert source._accumulation_plan is not None
    accumulated = _replay(target._accumulation_plan, source._accumulation_plan, rank)
    return bundle_gradient_modes(fresh, accumulated)


type _AliasSignature = tuple[
    tuple[ObjectRole, ...],
    tuple[Persistence, ...],
    tuple[str, ...],
    bool,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]


def _alias_signatures(
    program: LocalMotionProgram,
    bindings: Mapping[str, Any],
) -> dict[_AliasSignature, list[str]]:
    obj_by_ag: dict[str, list[ObjectSpec]] = {}
    alias_of: dict[str, str] = {}
    for obj in program.objects:
        obj_by_ag.setdefault(obj.alias_group_id, []).append(obj)
        alias_of[obj.object_id] = obj.alias_group_id
    names_by_ag: dict[str, list[str]] = {}
    for item in bindings.get("registrations", ()):
        ag_id = alias_of.get(item["object_id"], item["object_id"])
        names_by_ag.setdefault(ag_id, []).append(registration_name(item))
    for item in bindings.get("gradients", ()):
        if "gradient_object_id" in item:
            oid = item["gradient_object_id"]
            ag_id = alias_of.get(oid, oid)
            names_by_ag.setdefault(ag_id, []).append(item["parameter_name"] + ".grad")
    sharded = set(bindings.get("weight_shards", ())) | set(
        bindings.get("gradient_shards", ())
    )
    producers: dict[str, list[str]] = {}
    consumers: dict[str, list[str]] = {}
    mutators: dict[str, list[str]] = {}
    for task in program.tasks:
        for oid in task.outputs:
            producers.setdefault(oid, []).append(task.task_id)
        for oid in task.inputs:
            consumers.setdefault(oid, []).append(task.task_id)
        for mut in task.mutations:
            mutators.setdefault(mut.object_id, []).append(task.task_id)
    signatures: dict[_AliasSignature, list[str]] = {}
    for ag in program.alias_groups:
        objs = obj_by_ag.get(ag.alias_group_id, [])
        sig: _AliasSignature = (
            tuple(o.role for o in objs),
            tuple(o.persistence for o in objs),
            tuple(sorted(names_by_ag.get(ag.alias_group_id, ()))),
            ag.alias_group_id in sharded,
            tuple(sorted({t for o in objs for t in producers.get(o.object_id, ())})),
            tuple(sorted({t for o in objs for t in consumers.get(o.object_id, ())})),
            tuple(sorted({t for o in objs for t in mutators.get(o.object_id, ())})),
        )
        signatures.setdefault(sig, []).append(ag.alias_group_id)
    return signatures


def _project_schedule(target: Plan, source: Plan) -> MemorySchedule | None:
    """Project a schedule across workers that differ only in rank-private activations.

    Different GPU generations can select target-specific kernels (for example,
    a fused normalization/clipping kernel vs. a decomposed fallback) that save
    a different number of local step-scoped activations inside a stage while
    preserving the exact task DAG, recompute alternatives, and every persistent
    or collective tensor. Map every persistent/collective alias group 1-to-1 and
    project each stage's rank-private activation policy onto the target's local
    activations; the caller still validates, simulates, physically admits, and
    verifies collective order on the result.
    """
    ours, theirs = target._costed_program, source._costed_program
    if (
        len(ours.tasks) != len(theirs.tasks)
        or any(
            (t1.task_id, t1.resource, t1.dependencies, t1.phase, t1.requires_entrypoint)
            != (
                t2.task_id,
                t2.resource,
                t2.dependencies,
                t2.phase,
                t2.requires_entrypoint,
            )
            for t1, t2 in zip(ours.tasks, theirs.tasks, strict=True)
        )
        or len(ours.task_alternative_groups) != len(theirs.task_alternative_groups)
        or any(
            g1.group_id != g2.group_id
            or tuple((o.option_id, o.active_task_ids) for o in g1.options)
            != tuple((o.option_id, o.active_task_ids) for o in g2.options)
            for g1, g2 in zip(
                ours.task_alternative_groups,
                theirs.task_alternative_groups,
                strict=True,
            )
        )
    ):
        return None
    src_sigs = _alias_signatures(theirs, source.program.bindings)
    dst_sigs = _alias_signatures(ours, target.program.bindings)
    if src_sigs.keys() != dst_sigs.keys():
        return None
    src_boundary = {
        r.alias_group_id
        for r in (*source.program.initial_residency, *source.program.final_residency)
    }
    dst_boundary = {
        r.alias_group_id
        for r in (*target.program.initial_residency, *target.program.final_residency)
    }
    mapping: dict[str, tuple[str, ...]] = {}
    for sig, src_ags in src_sigs.items():
        dst_ags = dst_sigs[sig]
        if len(src_ags) == len(dst_ags):
            for s_ag, d_ag in zip(src_ags, dst_ags, strict=True):
                mapping[s_ag] = (d_ag,)
            continue
        roles, pers, names, is_sharded, _, _, _ = sig
        if (
            is_sharded
            or names
            or set(roles) != {ObjectRole.ACTIVATION}
            or set(pers) != {Persistence.STEP}
            or any(ag in src_boundary for ag in src_ags)
            or any(ag in dst_boundary for ag in dst_ags)
        ):
            return None
        for index, s_ag in enumerate(src_ags):
            mapping[s_ag] = (dst_ags[index],) if index < len(dst_ags) else ()
        if len(dst_ags) > len(src_ags):
            mapping[src_ags[-1]] = (
                *mapping[src_ags[-1]],
                *dst_ags[len(src_ags) :],
            )
    mapped_init = tuple(
        ResidencySpec(d_ag, item.location)
        for item in source.program.initial_residency
        for d_ag in mapping[item.alias_group_id]
    )
    mapped_final = tuple(
        ResidencySpec(d_ag, item.location)
        for item in source.program.final_residency
        for d_ag in mapping[item.alias_group_id]
    )
    if (
        mapped_init != target.program.initial_residency
        or mapped_final != target.program.final_residency
    ):
        return None
    return MemorySchedule(
        initial_residency=tuple(
            ResidencySpec(d_ag, item.location)
            for item in source.schedule.initial_residency
            for d_ag in mapping[item.alias_group_id]
        ),
        final_residency=tuple(
            ResidencySpec(d_ag, item.location)
            for item in source.schedule.final_residency
            for d_ag in mapping[item.alias_group_id]
        ),
        actions=tuple(
            replace(action, alias_group_id=d_ag)
            for action in source.schedule.actions
            for d_ag in mapping[action.alias_group_id]
        ),
    )


def _replay(target: Plan, source: Plan, rank: int) -> Plan:
    if target is source:
        return target
    ours, theirs = target._costed_program, source._costed_program
    # Names alone are not a topology contract. Require the same flow of data
    # between tasks, alternatives, alias ownership and invocation boundaries.
    # Shapes and local implementations may differ; replay and admission use only
    # the target's.
    compatible = (
        target.program.initial_residency == source.program.initial_residency
        and target.program.final_residency == source.program.final_residency
        and ours.task_alternative_groups == theirs.task_alternative_groups
        and tuple(replace(t, profile_id="local") for t in ours.tasks)
        == tuple(replace(t, profile_id="local") for t in theirs.tasks)
        and tuple(replace(a, size_bytes=0, transfer=None) for a in ours.alias_groups)
        == tuple(replace(a, size_bytes=0, transfer=None) for a in theirs.alias_groups)
        and tuple(replace(o, size_bytes=0, offset_bytes=0) for o in ours.objects)
        == tuple(replace(o, size_bytes=0, offset_bytes=0) for o in theirs.objects)
    )
    if compatible:
        schedule = source.schedule
    else:
        projected = _project_schedule(target, source)
        if projected is None:
            raise PlanInfeasibleError(
                "common scheduling requires matching task and storage topology",
                kind="coordinated_topology",
            )
        schedule = projected
    if target.memory_layout is None or target._admission_facts is None:
        raise ValueError("coordinated execution requires physical admission evidence")
    _, config = simulation_inputs(
        target.profiled_program,
        target.memory_budgets,
        target.communication_info,
        target.pool_memory,
        target.reserved_spill_bytes,
    )
    schedule.validate(ours, source.selections)
    simulation = simulate(
        ours, schedule, selections=source.selections, config=config
    )
    selected = ProgramPlanResult(
        ours,
        SearchOptions(),
        target.program.initial_residency,
        target.program.final_residency,
        config,
        schedule,
        source.selections,
        simulation,
        source.diagnostics,
    )
    certified = build_fixed_layout_admission(
        selected,
        target._admission_facts,
        dynamic_alias_group_ids=caller_output_aliases(ours),
    )
    duration = certified.simulation.makespan_ns
    selection = source.diagnostics.selected_selection_id
    diagnostics = PlanningDiagnostics(
        INCUMBENT_CANDIDATE_ID,
        selection,
        duration,
        (
            ResolvedProgramDiagnostics(
                selection,
                tuple(
                    TaskAlternativeChoiceDiagnostic(s.group_id, s.option_id)
                    for s in source.selections
                ),
                INCUMBENT_CANDIDATE_ID,
                duration,
                (),
                incumbent=IncumbentDiagnostic(
                    "valid",
                    duration,
                    certified.layout.required_bytes,
                    True,
                    schedule_digest=schedule.digest,
                    found_by=(
                        f"worker {rank}: {source.diagnostics.selected_candidate_id}"
                    ),
                    found_at_capacity_bytes=source.effective_execution_bytes,
                ),
            ),
        ),
        search="coordinated_schedule",
    )
    return replace(
        target,
        schedule=schedule,
        selections=source.selections,
        timeline=certified.simulation,
        memory_layout=certified.layout,
        diagnostics=diagnostics,
        _accumulation_plan=None,
    )
