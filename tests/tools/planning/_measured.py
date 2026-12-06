"""Small saved compute/memory evidence for CPU corpus and planner tests."""

from dataclasses import replace

from engine_tests.offline._example import measured as example_program
from localmotion import apply_measurements
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.allocations.events import (
    TaskAllocationEvent,
    TaskAllocationOperation,
)
from localmotion.task.layout import reconcile_compiled_task_layout
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import TaskStorageContract


def measured(original=None):
    original = example_program() if original is None else original
    measurements = original.measurements
    storage = TaskStorageContract.build((), (), ())
    for key, record in measurements.tasks.items():
        size = record.workspace_bytes
        trace = tuple(
            TaskAllocationEvent(0, operation, size, size)
            for operation in (
                TaskAllocationOperation.ALLOCATE,
                TaskAllocationOperation.FREE,
            )
            if size
        )
        measurement = TaskObservation(
            1000, size, size, (), (1000,), "fixture", allocation_trace=trace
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
        original.program,
        executables={key: b"not executed" for key in measurements.tasks},
        bindings={
            "manifests": {
                key: {"storage_contract": storage.to_dict(), "root_allocations": []}
                for key in measurements.tasks
            },
            "entrypoints": [
                {"task_id": task.task_id, "input_slots": [], "output_slots": []}
                for task in original.program.tasks
            ],
        },
    )
    return apply_measurements(program, measurements)
