"""CPU source, cost and admission rechecks for saved operation Plans."""

from dataclasses import replace

from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.measurement.apply import apply_measurements
from localmotion.planning.admission.program import program_admission
from localmotion.planning.costs import simulation_inputs
from localmotion.planning.memory_search.admission.layout.dependencies import (
    simulator_reuse_dependencies,
)
from localmotion.planning.training.bind import bind_training
from localmotion.planning.training.optimizer_shards import local_optimizer_shards
from localmotion.planning.training.publications import elide_weight_gathers
from localmotion.simulator import SimulationAdmission, simulate
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    TemplateUse,
    instantiate_template,
)
from localmotion_client.config.plan_candidates import OPTIMIZER_ORDERINGS


def validate_plan(
    inventory: TemplateInventory,
    use: TemplateUse,
    ordering: StepDataOrdering | None,
    source: MeasuredProgram,
    plan: Plan,
) -> None:
    """Re-derive saved IR and replay its schedule; never search or compile."""
    setup = inventory.layouts.setup
    if (plan._accumulation_plan is not None) != (use.kind == "forward_backward"):
        raise ValueError("saved Plan is missing or adds a gradient accumulation path")
    program = instantiate_template(
        inventory.templates[use.template], use, source.program
    )
    measured = apply_measurements(program, source.measurements)
    ordering = ordering if use.kind in ("step", "forward_backward") else None
    rank = inventory.templates[use.template].binding.logical_rank
    worker_memory = setup.config.worker_memory(rank)
    budgets = MemoryBudgets(
        int(worker_memory.device_gib * (1 << 30)),
        int(worker_memory.spill_gib * (1 << 30)),
    )
    for accumulated, path in ((False, plan), (True, plan._accumulation_plan)):
        if path is None:
            continue
        optimizer_ordering = path.program.bindings.get(
            "optimizer_ordering", "stage_interleaved"
        )
        if optimizer_ordering not in OPTIMIZER_ORDERINGS or (
            optimizer_ordering != "stage_interleaved" and use.kind != "step"
        ):
            raise ValueError("invalid optimizer ordering for the saved operation")
        expected = replace(
            measured,
            program=bind_training(
                program,
                ordering,
                accumulate=accumulated,
                optimizer_ordering=optimizer_ordering,
            ),
        )
        # Older saved Plans publish the full weights. Both traversals must be
        # reproducible from the original measured Program before admission.
        if path.measured_program.digest != expected.digest:
            expected = elide_weight_gathers(expected)
        if path.program.bindings.get("optimizer_spill_sources"):
            expected = local_optimizer_shards(expected)
        if path.measured_program.digest != expected.digest:
            raise ValueError(
                "saved Plan differs from its source operation/count/ordering"
            )
        if (
            path.memory_budgets != budgets
            or path.program.parallelism != setup.context.parallelism
        ):
            raise ValueError("saved Plan differs from requested budgets or parallelism")
        if path.simulation_only_reasons:
            raise ValueError("saved training Plan is simulation-only")
        if (
            path.pool_memory != plan.pool_memory
            or path.communication_info != plan.communication_info
        ):
            raise ValueError(
                "saved gradient paths disagree on pool or communication evidence"
            )
        costed, config = simulation_inputs(
            expected,
            budgets,
            path.communication_info,
            path.pool_memory,
            path.reserved_spill_bytes,
        )
        if costed.digest != path._costed_program.digest:
            raise ValueError("saved Plan costed program differs from its measurements")
        facts = program_admission(
            expected,
            costed,
            path.effective_execution_bytes - path.fixed_device_bytes,
            path.communication_info,
        )
        if (
            facts is None
            or path._admission_facts is None
            or facts.digest != path._admission_facts.digest
        ):
            raise ValueError(
                "saved Plan allocation facts differ from measured evidence"
            )
        layout = path.memory_layout
        assert layout is not None
        device = costed.devices[0].device_id
        replay = simulate(
            costed,
            path.schedule,
            selections=path.selections,
            config=config,
            admission=SimulationAdmission(
                initial_physical_bytes=((device, layout.required_bytes),),
                device_capacity_bytes=((device, layout.pool_capacity_bytes),),
                unlisted_delta_bytes=0,
                reuse_dependencies=simulator_reuse_dependencies(
                    layout.reuse_dependencies
                ),
            ),
        )
        # Fresh/additive modes may enlarge a common fixed arena after simulation;
        # its padded physical peak is re-admitted by joint_memory. Scheduling and
        # retained spill evidence must still match this exact saved invocation.
        if (
            replay.makespan_ns != path.timeline.makespan_ns
            or replay.spill_peak_bytes != path.timeline.spill_peak_bytes
            or replay.spill_transient_peak_bytes
            != path.timeline.spill_transient_peak_bytes
            or replay.spill_transient_end_bytes
            != path.timeline.spill_transient_end_bytes
        ):
            raise ValueError(
                "saved Plan timing/spill evidence differs from schedule replay"
            )
