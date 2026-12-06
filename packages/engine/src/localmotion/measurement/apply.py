"""CPU-only application of supplied measurements; never measures or fills guesses."""

from __future__ import annotations

from dataclasses import replace

from localmotion.artifacts._values import freeze
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.measurements import Measurements, TaskMeasurement
from localmotion.artifacts.program import Program
from localmotion.communication.task_costs import task_collectives


def apply_measurements(program: Program, measurements: Measurements) -> MeasuredProgram:
    """Attach measurements to a Program, ready for planning.

    Every task form needs a workspace size, and every one but a collective
    task a duration. A workspace size
    missing from ``measurements`` comes from what the build recorded, which a
    supplied value may exceed but not undercut; nothing else missing is
    filled in. A collective task takes its timing,
    and may take its workspace, from `CommunicationInfo` during planning.
    Estimated memory leaves a Plan simulation-only. It runs on the CPU and
    needs no process group.

    Parameters
    ----------
    program : Program
        The Program to attach measurements to.
    measurements : Measurements
        Measurements for the Program's setup, such as `measure_computation` returns,
        with any overlay merged.

    Returns
    -------
    MeasuredProgram
        The Program with each task form's measurement.

    Raises
    ------
    ValueError
        If the measurements' setup differs from the Program's, a measurement is for
        another implementation, a duration or memory size is missing, a
        supplied size is below the recorded one, or a collective task has a
        timing.
    """
    # TaskMeasurement records are immutable. MeasuredProgram snapshots the editable
    # collection/setup/metadata below; serializing every task here needlessly
    # copies and freezes potentially large allocation traces a second time.
    if program.setup and freeze(program.setup) != freeze(measurements.setup):
        raise ValueError(
            "measurement setup differs from the Program target/build setup"
        )
    missing: list[str] = []
    applied = {}
    communication = task_collectives(program)
    for definition in program.task_definitions:
        key = definition.measurement_key
        record = measurements.tasks.get(key)
        if key in communication:
            record = record or TaskMeasurement()
            if (
                record.duration_seconds is not None
                or record.resource_phases
                or record.overlap_costs
            ):
                raise ValueError(
                    f"{key}: supply collective timing through CommunicationInfo"
                )
        elif record is None or record.duration_seconds is None:
            missing.append(f"{key}: duration_seconds")
        if record is None:
            if definition.workspace_bytes is None:
                missing.append(f"{key}: workspace_bytes")
            continue
        if record.compatibility_digest not in (None, definition.compatibility_digest):
            raise ValueError(
                f"{key}: task implementation/layout does not match measurement"
            )
        workspace = record.workspace_bytes
        known_workspace = (
            program.bindings.get("compiler_memory", {})
            .get(key, {})
            .get("known_workspace_bytes", 0)
        )
        metadata = record.metadata
        if workspace is None:
            workspace = definition.workspace_bytes
            if workspace is not None:
                metadata = dict(metadata, memory_kind="static", memory_source="program")
        elif workspace < max(definition.workspace_bytes or 0, known_workspace):
            raise ValueError(
                f"{key}: workspace is smaller than compiler-visible memory"
            )
        if workspace is None:
            if key in communication:
                metadata = dict(metadata, memory_source="communication_info")
            else:
                missing.append(f"{key}: workspace_bytes")
        if (
            workspace == record.workspace_bytes
            and definition.compatibility_digest == record.compatibility_digest
            and metadata is record.metadata
        ):
            applied[key] = record
        else:
            applied[key] = replace(
                record,
                workspace_bytes=workspace,
                compatibility_digest=definition.compatibility_digest,
                metadata=metadata,
            )
    overhead = measurements.fixed_device_bytes
    metadata = dict(measurements.metadata)
    if overhead is None:
        missing.append("fixed_device_bytes (runtime/provider overhead)")
    if missing:
        raise ValueError("incomplete measurements:\n  " + "\n  ".join(missing))
    assert overhead is not None
    result = MeasuredProgram(program, applied, measurements.setup, overhead, metadata)
    # Check timings before adding any collective costs.
    result._compute_measurements()
    return result
