"""Warm, time and validate one finalized task using the ordinary allocator."""

from collections.abc import Callable, Mapping, Sequence
from statistics import median
from time import perf_counter_ns
from typing import Any

import torch

from localmotion.artifacts._values import plain
from localmotion.artifacts.measurements import TaskMeasurement
from localmotion.errors import CaptureError
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.allocations.events import TaskAllocationOperation
from localmotion.task.layout import reconcile_compiled_task_layout
from localmotion.task.manifest import ExecutableRootAllocation
from localmotion.task.measurement_options import MeasurementOptions
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import TaskStorageContract

from .event_timing import EventTimer
from .observation.observe import observe_task
from .recompute import WorkSample
from .timing import collect_timing_samples, condition_task


def measure_task(
    function: Callable[..., Any],
    arguments: Sequence[Any],
    manifest: Mapping[str, Any],
    *,
    device: torch.device,
    options: MeasurementOptions,
    backward: bool = False,
    continue_while: Callable[[bool, bool], bool] | None = None,
    check: Callable[[str | None], None] | None = None,
) -> TaskMeasurement:
    started = perf_counter_ns()
    cold = observe_task(function, arguments, device=device)
    cold_done = perf_counter_ns()
    observations = [observe_task(function, arguments, device=device)]
    sample = WorkSample() if backward else None

    # Reuse the two remaining observations. No extra invocations (including
    # distributed collectives), and no attribution events in the timed loop.
    def observed_call(*args: Any) -> Any:
        assert sample is not None
        return sample.observe(function, *args)

    for _ in range(2):
        observations.append(
            observe_task(
                observed_call if sample else function, arguments, device=device
            )
        )
    observed = perf_counter_ns()
    # All ranks must validate before any rank starts more communicating samples.
    # Otherwise one worker can enter provider cleanup while its peers keep timing.
    try:
        work = sample.resolve() if sample else None
        storage = TaskStorageContract.from_dict(plain(manifest["storage_contract"]))
        contracts = [
            TaskAllocationContract.capture(item.trace, storage) for item in observations
        ]
        if len({item.compatibility_digest for item in contracts}) != 1:
            raise CaptureError(
                "allocation requests change across repeated warmed executions"
            )
        if any(item.persistent_bytes for item in observations):
            raise CaptureError(
                "warmed task retains anonymous allocations; "
                "resource setup is unresolved"
            )
        baseline = observations[0]
        if any(
            item.input_bindings != baseline.input_bindings for item in observations[1:]
        ):
            raise CaptureError(
                "output/input aliases change across repeated warmed executions"
            )
    except Exception as error:
        if check is not None:
            check(str(error))
        raise
    if check is not None:
        check(None)
    validated = perf_counter_ns()
    timer = EventTimer(lambda: function(*arguments))
    conditioning = condition_task(
        timer.sample, options=options, continue_while=continue_while
    )
    conditioned = perf_counter_ns()
    # Keep allocation decoding, validation and task preparation before this
    # adjacent conditioning/timing pair, so CPU work cannot cool the task here.
    timing = collect_timing_samples(
        timer.sample, options=options, continue_while=continue_while
    )
    timed = perf_counter_ns()
    samples = tuple(sample / 1e9 for sample in timing.samples)
    duration = median(samples)
    output_ordinals = {
        event.allocation_ordinal
        for event in baseline.trace
        if event.output_leaf_indices
    }
    temporary_trace = tuple(
        event
        for event in baseline.trace
        if not (
            event.operation is TaskAllocationOperation.FREE
            and event.allocation_ordinal in output_ordinals
        )
    )
    measurement = TaskObservation(
        runtime_ns=round(duration * 1e9),
        workspace_requested_bytes=baseline.workspace_requested_bytes,
        workspace_charged_bytes=baseline.workspace_bytes,
        workspace_extent_bytes=(),
        samples_ns=tuple(round(item * 1e9) for item in samples),
        provenance="native-allocator-observer+cuda-events",
        allocation_trace=temporary_trace,
        output_input_bindings=baseline.input_bindings,
        allocation_contract=contracts[0],
        off_device_output_leaves=baseline.off_device_outputs,
    )
    layout = reconcile_compiled_task_layout(
        storage,
        measurement,
        root_allocations=tuple(
            ExecutableRootAllocation(**dict(value))
            for value in manifest["root_allocations"]
        ),
    )
    finished = perf_counter_ns()
    return TaskMeasurement(
        duration_seconds=duration,
        workspace_bytes=baseline.workspace_bytes,
        metadata={
            **({"backward_work": work.as_dict()} if work is not None else {}),
            "duration_kind": "measured",
            "memory_kind": "measured",
            "source": "native-allocator-observer+cuda-events",
            "allocation_trace": [item.to_dict() for item in baseline.trace],
            "allocation_contract": contracts[0].to_dict(),
            "output_input_bindings": [
                item.to_dict() for item in baseline.input_bindings
            ],
            "off_device_output_leaves": baseline.off_device_outputs,
            "compiled_layout": layout.identity(),
            "samples_seconds": samples,
            "timing_relative_mad": timing.relative_mad,
            "timing_half_drift": timing.half_drift,
            "timing_unstable": timing.unstable(options),
            "sampling": timing.window.to_dict(),
            "conditioning": conditioning.to_dict(),
            "measurement_options": options.to_dict(),
            "measurement_wall_ns": finished - started,
            "phase_timings_ns": {
                "cold_observation": cold_done - started,
                "warm_observations": observed - cold_done,
                "validation": validated - observed,
                "conditioning": conditioned - validated,
                "timing": timed - conditioned,
                "layout": finished - timed,
            },
            "allocation_observation_timings_ns": [
                dict(item.phase_timings_ns) for item in (cold, *observations)
            ],
            "warmup_persistent_bytes": cold.persistent_bytes,
            "coverage": "observed paths; physical execution admission is separate",
        },
    )
