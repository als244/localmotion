"""Use the detailed occupancy renderer with the public, saved Plan artifacts."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from localmotion.artifacts._values import plain
from localmotion.artifacts.plan import Plan
from localmotion.artifacts.task_names import task_form_names, task_parts
from localmotion.communication.transfers import transfer_collectives
from localmotion.diagnostics.occupancy import attribute
from localmotion.diagnostics.occupancy.alternatives import alternatives_data
from localmotion.diagnostics.occupancy.page import page_data
from localmotion.diagnostics.transfer_phases.predicted import (
    collective_shape,
    predicted_phases,
)
from localmotion.planning.serialization.simulation_result import simulation_result_value
from localmotion.schema import TASK_COST_ID, TASK_COSTS

from .bandwidth import bandwidth_details
from .stages import stage_modules, task_positions
from .transfer_names import transfer_names


def occupancy_data(
    plan: Plan,
    *,
    description: str = "",
    diagnostics: Mapping[str, Any] | None = None,
    tokens_per_step: int | None = None,
    rank: int | None = None,
) -> dict[str, Any]:
    """Attribute recorded schedules and physical leases; never simulate again.

    ``tokens_per_step`` is the step's token count for the summary's rate: what
    the Plan schedules for a predicted view, what the request supplied for a
    traced one.
    """
    return next(
        occupancy_views(
            plan,
            [(rank, description)],
            diagnostics=diagnostics,
            tokens_per_step=tokens_per_step,
        )
    )


def occupancy_views(
    plan: Plan,
    labels: Iterable[tuple[int | None, str]],
    *,
    diagnostics: Mapping[str, Any] | None = None,
    tokens_per_step: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Attribute one timeline, then apply each rank's collective and link data."""
    communication = plan.communication_info
    rates = {}
    for direction in ("fetch", "evict"):
        solo = getattr(communication, f"{direction}_bytes_per_second")
        concurrent = getattr(communication, f"{direction}_concurrent_bytes_per_second")
        rates[f"{direction}_solo_bandwidth_bytes_per_second"] = solo
        rates[f"{direction}_concurrent_bandwidth_bytes_per_second"] = (
            solo if concurrent is None else concurrent
        )
        rates[f"{direction}_latency_ns"] = (
            getattr(communication, f"{direction}_latency_seconds") * 1e9
        )
    program: dict[str, Any] = plan._costed_program.to_dict()
    # Per-executable observations travel in the portable measurement metadata.
    # Attach them only to this report, leaving the planner's cost model alone.
    for cost in program[TASK_COSTS]:
        record = plan.measured_program.task_measurements.get(cost[TASK_COST_ID])
        if record is not None and "backward_work" in record.metadata:
            cost["backward_work"] = record.metadata["backward_work"]
    selection = {
        "schedule": plan.schedule.to_dict(),
        "selections": [choice.to_dict() for choice in plan.selections],
        "simulation_result": simulation_result_value(plan.timeline),
        "simulation": {
            "spill_capacity_bytes": plan.memory_budgets.spill_bytes,
            "devices": [rates],
        },
        "admission_certificate": {
            "layout": None
            if plan.memory_layout is None
            else plan.memory_layout.to_dict()
        },
    }
    result = attribute(selection, program, diagnostics=diagnostics)
    collective_tasks = plan.program.bindings.get("collective_tasks", {})
    allocation = plan.summary
    covers = task_parts(plan.program)
    places = task_positions(plan.program)
    modules = stage_modules(plan.program, places)
    common = page_data(
        result,
        plan=plan.program.name or "Plan",
        tokens_per_step=tokens_per_step,
        gpu_count=allocation["logical_ranks"],
        task_names=plan.program.bindings.get("task_names", {}),
        task_positions=places,
        transfer_names=transfer_names(
            plan.program,
            result,
            covers,
            {
                task: modules[stage]
                for task, (_, stage) in places.items()
                if stage in modules
            },
        ),
        task_collectives={
            task.task_id: collective_shape(
                record["operation"], record["tensor_bytes"], len(record["groups"][0])
            )
            for task in plan.program.tasks
            if (record := collective_tasks.get(task.measurement_id)) is not None
        },
    )
    common["alternatives"] = alternatives_data(
        program,
        [
            {"group_id": choice.group_id, "option_id": choice.option_id}
            for choice in plan.selections
        ],
        positions=_positions(plan, places),
        task_positions=places,
        modules=modules,
        labels={key: name.task for key, name in task_form_names(plan.program).items()},
        covers=covers,
        measured_ns=_measured(diagnostics),
    )
    common["configuration"] = execution_configuration(plan)
    transfers = (
        transfer_collectives(plan.program.bindings) if diagnostics is None else {}
    )
    action_sequences = {span.action_index: span.sequence for span in result.transfers}
    for rank, description in labels:
        data = {**common, "plan": description or common["plan"]}
        if diagnostics is None:
            collectives = {
                alias: [
                    (request.operation, request.tensor_bytes, len(request.ranks))
                    for request in requests
                    if rank is None or rank in request.ranks
                ]
                for alias, requests in transfers.items()
            }
            data["transfer_phases"] = predicted_phases(
                program, selection, collectives, action_sequences=action_sequences
            )
        data["allocation"] = allocation
        data["bandwidth"] = bandwidth_details(communication, rank)
        data["simulation_only_reasons"] = plan.simulation_only_reasons
        yield data


def execution_configuration(plan: Plan) -> dict[str, Any]:
    """Describe the ordering and execution choices saved for this worker."""
    bindings = plan.program.bindings
    template = bindings.get("preparation_template", {})
    build = template.get("build", {})
    parallel = plan.program.parallelism
    architecture = (
        template.get("model_build", {}).get("config", {}).get("architecture", {})
    )
    return {
        "ordering": plain(bindings.get("ordering")),
        "partition": plain(build.get("partition")),
        "chunking": plain(build.get("chunking")),
        "model_chunks": {
            name: value
            for name, value in architecture.items()
            if "chunk" in name and type(value) is int and value > 0
        },
        "retention": plain(build.get("graph_pair_policy")),
        "replicas": parallel.num_replicas if parallel else 1,
        "ranks_per_replica": parallel.ranks_per_replica if parallel else 1,
    }


def _positions(
    plan: Plan, places: Mapping[str, tuple[int, int]]
) -> dict[str, tuple[int, int]] | None:
    """Each alternative group belongs to the coordinate shared by its tasks."""
    placed: dict[str, tuple[int, int]] = {}
    for group in plan.program.task_alternative_groups:
        found = {
            places.get(task)
            for option in group.options
            for task in option.active_task_ids
        }
        place = next(iter(found)) if len(found) == 1 else None
        if place is None:
            return None
        placed[group.group_id] = place
    return placed


def _measured(diagnostics: Mapping[str, Any] | None) -> dict[str, list[int]]:
    """Each task's traced compute durations, in nanoseconds."""
    seen: dict[str, list[int]] = {}
    for record in (
        {} if diagnostics is None else diagnostics.get("tasks", {})
    ).values():
        compute = record.get("compute") or {}
        start = compute.get("compute_started_at_seconds")
        end = compute.get("compute_finished_at_seconds")
        if start is None or end is None or end < start:
            continue
        seen.setdefault(record["task_id"], []).append(round((end - start) * 1e9))
    return seen
