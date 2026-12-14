"""Opt-in task and transfer recording for one saved-Plan invocation."""

import time

import torch

from localmotion.diagnostics.collection import DiagnosticAssemblyError
from localmotion.diagnostics.step import StepDiagnostics
from localmotion.execution.recording.spec import (
    TracedInvocation,
    TracedTask,
    alias_accesses,
)
from localmotion.execution.recording.timing import ExecutionTiming
from localmotion.runtime.plan.tracing import TraceCapacities, trace_capacities

from .paths import ExecutionPath


class InvocationTrace:
    def __init__(self, path: ExecutionPath, capacity: TraceCapacities | None = None):
        plan = path.plan
        self.result: StepDiagnostics | None = None
        self._error: str | None = None
        self.timing = ExecutionTiming(
            path.bridge,
            tuple(task.entry.task_id for task in path.tasks),
            capacity
            or trace_capacities(
                ((task.task, task.memory_envelope) for task in path.tasks),
                plan.schedule.actions,
            ),
        )
        measurements = {
            measurement.measurement_id: measurement
            for measurement in plan._costed_program.measurements
        }
        names = plan.program.bindings.get("task_names", {})
        # Size the event pool before starting the clock. Only the capacity
        # comes from Measure, never the phases or timestamps.
        work_markers = {
            key: 2 * len(item.metadata["backward_work"]["intervals"])
            for key, item in plan.measured_program.task_measurements.items()
            if "backward_work" in item.metadata
        }
        self.description = TracedInvocation(
            tasks=tuple(
                TracedTask(
                    bound.entry,
                    measurements[bound.task.measurement_id].runtime_ns / 1e9,
                    ordinal,
                    names.get(bound.entry.task_id, bound.entry.task_id),
                    work_markers.get(bound.task.measurement_id, 0),
                )
                for ordinal, bound in enumerate(path.tasks)
            ),
            actions=plan.schedule.actions,
            simulation=plan.timeline,
            alias_accesses=alias_accesses(
                plan._costed_program,
                ((ordinal, bound.task) for ordinal, bound in enumerate(path.tasks)),
            ),
        )
        numerical = [b.entry.task_id for b in path.tasks if b.task.phase != "control"]
        self.first, self.last = numerical[0], numerical[-1]

    def prepare(self) -> None:
        """Allocate and bind this worker's recorder before the entry rendezvous."""

        self.timing.arm(self.description)

    def start(self) -> None:
        armed = self.timing.armed
        assert armed is not None
        stream = torch.cuda.current_stream()
        armed.timeline = self.timing.begin_invocation(0, stream)
        self.timing.record_origin(stream)
        self.timing.begin_armed_runtime_trace(armed, 0)
        armed.dispatch_call_started_ns = time.perf_counter_ns()

    def dispatched(self) -> None:
        assert self.timing.armed is not None
        self.timing.armed.dispatch_call_finished_ns = time.perf_counter_ns()

    def finish(self) -> None:
        try:
            self.timing.mark_cycle_end()
            try:
                self.result = self.timing.collect_step_diagnostics()
            except DiagnosticAssemblyError as error:
                self._error = str(error)
        finally:
            self.timing.release()

    @property
    def diagnostics(self) -> StepDiagnostics | None:
        """Optional view errors are observed separately from invocation completion."""
        if self._error is not None:
            raise DiagnosticAssemblyError(self._error)
        return self.result

    def cancel(self) -> None:
        try:
            self.timing.cancel()
        finally:
            self.timing.release()
