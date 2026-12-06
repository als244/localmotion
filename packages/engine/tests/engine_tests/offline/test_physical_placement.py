"""Fixed executable placement need not fit a different, first-fit allocator."""

from dataclasses import replace

import pytest

from engine_tests.planning.memory_search._examples import COMPUTE, DEVICE
from localmotion import MemoryBudgets, apply_measurements, plan_program
from localmotion.errors import PlanInfeasibleError
from localmotion.ir import (
    AliasGroupSpec,
    LocalMotionProgram,
    MemoryLocation,
    ObjectSpec,
    ResidencySpec,
    TaskCost,
    TaskSpec,
)
from localmotion.planning.admission.program import program_admission
from localmotion.planning.costs import simulation_inputs
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.allocations.events import (
    TaskAllocationEvent,
    TaskAllocationOperation,
)
from localmotion.task.layout import reconcile_compiled_task_layout
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import TaskStorageContract

from ._costed_fixture import split_costed_program
from ._example import communication, options


def test_fixed_plan_reuses_space_that_fragments_dynamic_replay():
    # Initial first-fit order is A/B/C. A and C die together, leaving two
    # disjoint 256-byte holes around B. A fixed layout can place B at the end
    # and reuse A/C's adjacent slots for the later 512-byte workspace.
    captured = LocalMotionProgram(
        devices=(DEVICE,),
        alias_groups=tuple(AliasGroupSpec(a, "cuda_0", 256) for a in "abc"),
        objects=tuple(ObjectSpec(a, a, 0, 256) for a in "abc"),
        measurements=(
            TaskCost("first", 10, 0, "first"),
            TaskCost("last", 10, 512, "last"),
        ),
        tasks=(
            TaskSpec("first", COMPUTE, "first", inputs=("a", "b", "c")),
            TaskSpec("last", COMPUTE, "last", inputs=("b",), dependencies=("first",)),
        ),
    )
    program, measurements = split_costed_program(
        captured,
        initial_residency=tuple(ResidencySpec(a, MemoryLocation.DEVICE) for a in "abc"),
        fixed_device_bytes=0,
    )
    storage = TaskStorageContract.build((), (), ())
    for key, record in measurements.tasks.items():
        size = record.workspace_bytes
        trace = (
            ()
            if not size
            else tuple(
                TaskAllocationEvent(0, operation, size, size)
                for operation in (
                    TaskAllocationOperation.ALLOCATE,
                    TaskAllocationOperation.FREE,
                )
            )
        )
        measurement = TaskObservation(
            10, size, size, (), (10,), "fixture", allocation_trace=trace
        )
        measurements.tasks[key] = replace(
            record,
            metadata={
                "duration_kind": "static",
                "memory_kind": "static",
                "allocation_trace": [event.to_dict() for event in trace],
                "allocation_contract": TaskAllocationContract.capture(
                    trace, storage
                ).to_dict(),
                "compiled_layout": reconcile_compiled_task_layout(
                    storage, measurement
                ).identity(),
                "output_input_bindings": [],
                "off_device_output_leaves": [],
            },
        )
    measurements.metadata["memory_kind"] = "static"
    program = replace(
        program,
        executables={key: b"fixture: not executed" for key in measurements.tasks},
        bindings={
            "manifests": {
                key: {"storage_contract": storage.to_dict(), "root_allocations": []}
                for key in measurements.tasks
            },
            "entrypoints": [
                {"task_id": key, "input_slots": [], "output_slots": []}
                for key in measurements.tasks
            ],
        },
    )
    measured = apply_measurements(program, measurements)
    budgets = MemoryBudgets(768, 768)
    costed, config = simulation_inputs(measured, budgets, communication())
    facts = program_admission(measured, costed, 768)
    search = options()
    with pytest.raises(PlanInfeasibleError):
        search.resolved_algorithm(
            costed,
            initial_residency=program.initial_residency,
            final_residency=(),
            config=config,
            generic=search.generic,
            workers=1,
            admission=facts,
            placement=facts,
        )

    plan = plan_program(
        measured,
        memory_budgets=budgets,
        communication_info=communication(),
        search_options=search,
    )
    assert plan.memory_layout is not None
    assert plan.memory_layout.required_bytes == 768
    assert plan.timeline.makespan_ns == 20
