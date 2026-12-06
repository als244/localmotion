from dataclasses import FrozenInstanceError, replace

import pytest

from localmotion import (
    MeasuredProgram,
    Measurements,
    TaskMeasurement,
    apply_measurements,
)
from localmotion.ir import TaskOverlapCost, TaskResourcePhase

from ._example import measurements, program


def test_program_has_structure_without_fake_timings():
    value = program().to_dict()
    assert "measurements" not in value
    assert "duration_seconds" not in str(value)
    assert value["task_definitions"][0]["workspace_bytes"] is None
    with pytest.raises(FrozenInstanceError):
        program().name = "changed"


def test_graph_validation_is_shared_with_existing_ir():
    p = program()
    with pytest.raises(ValueError, match="unknown measurement"):
        replace(p, tasks=(replace(p.tasks[0], measurement_id="missing"),))


def test_missing_memory_is_not_zero():
    with pytest.raises(ValueError) as error:
        apply_measurements(
            program(), Measurements(tasks={"update_impl": TaskMeasurement(1e-6)})
        )
    assert "workspace_bytes" in str(error.value)
    assert "fixed_device_bytes" in str(error.value)


def test_static_memory_requires_only_duration():
    p = program(workspace=16)
    result = apply_measurements(
        p,
        Measurements(
            tasks={
                "update_impl": TaskMeasurement(1e-6),
                "boundary": TaskMeasurement(0),
            },
            fixed_device_bytes=20,
            metadata={"memory_kind": "static"},
        ),
    )
    assert result.estimated_memory == ()
    assert result.task_measurements["update_impl"].workspace_bytes == 16
    with pytest.raises(ValueError, match="smaller than compiler"):
        apply_measurements(
            p, Measurements(tasks={"update_impl": TaskMeasurement(1e-6, 0)})
        )


def test_missing_durations_are_not_estimated_implicitly():
    with pytest.raises(ValueError, match="duration_seconds"):
        apply_measurements(program(workspace=0), Measurements(fixed_device_bytes=0))


def test_measurement_snapshot_and_metadata_are_independent():
    inputs = measurements()
    inputs.setup["gpu"] = {"name": "H100"}
    result = apply_measurements(program(), inputs)
    inputs.tasks["update_impl"] = TaskMeasurement(100, 100)
    inputs.setup["gpu"]["name"] = "different"
    result.measurements.tasks.clear()
    assert result.task_measurements["update_impl"].duration_seconds == 1e-6
    assert result.setup["gpu"]["name"] == "H100"
    with pytest.raises(TypeError):
        result.setup["gpu"]["name"] = "mutate"
    with pytest.raises(TypeError):
        result.task_measurements["update_impl"] = TaskMeasurement(2)


def test_reapplied_measurements_reuse_immutable_records_with_independent_collections():
    phases = [TaskResourcePhase(1000)]
    overlaps = [TaskOverlapCost("fetch", 64, 0.5, 0.75)]
    trace = {"events": [[1, 2, 3]], "memory_kind": "measured"}
    inputs = measurements()
    inputs.metadata["source"] = {"labels": ["measured"]}
    inputs.tasks["update_impl"] = TaskMeasurement(
        1e-6, 16, "implementation-v1", phases, overlaps, trace
    )
    result = apply_measurements(program(), inputs)
    phases.clear()
    overlaps.clear()
    trace["events"][0][0] = 99
    inputs.metadata["source"]["labels"].clear()
    inputs.tasks.clear()
    assert result.task_measurements["update_impl"].resource_phases == (
        TaskResourcePhase(1000),
    )
    assert result.task_measurements["update_impl"].metadata["events"] == ((1, 2, 3),)
    assert result.metadata["source"]["labels"] == ("measured",)
    reapplied = apply_measurements(result.program, result.measurements)
    assert reapplied.to_dict() == result.to_dict()
    assert all(
        reapplied.task_measurements[key] is record
        for key, record in result.task_measurements.items()
    )


@pytest.mark.parametrize("name", ["resource_phases", "overlap_costs"])
def test_task_measurement_requires_immutable_timing_records(name):
    with pytest.raises(TypeError, match=name):
        TaskMeasurement(**{name: [{"invalid": []}]})


def test_merge_overwrites_values_preserving_only_unchanged_evidence():
    original = Measurements(
        tasks={
            "t": TaskMeasurement(
                1.0,
                128,
                metadata={"duration_kind": "measured", "memory_kind": "measured"},
            )
        }
    )
    timed = original.merge(Measurements(tasks={"t": TaskMeasurement(2.0)}))
    assert timed.tasks["t"].workspace_bytes == 128
    assert timed.tasks["t"].metadata["memory_kind"] == "measured"
    assert timed.tasks["t"].metadata["duration_kind"] == "estimated"
    resized = timed.merge(Measurements(tasks={"t": TaskMeasurement(workspace_bytes=0)}))
    assert resized.tasks["t"].workspace_bytes == 0
    assert resized.tasks["t"].metadata["memory_kind"] == "estimated"
    assert original.tasks["t"].duration_seconds == 1.0


def test_incompatible_measurements_rejected():
    p = replace(program(), setup={"gpu": "H100"})
    with pytest.raises(ValueError, match="setup"):
        apply_measurements(p, measurements())
    data = measurements()
    data.tasks["update_impl"] = TaskMeasurement(
        1e-6, 16, compatibility_digest="different"
    )
    with pytest.raises(ValueError, match="implementation/layout"):
        apply_measurements(program(), data)
    with pytest.raises(ValueError, match="setups"):
        measurements().merge(Measurements(setup={"gpu": "other"}))


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_numeric_measurements_rejected(value):
    with pytest.raises(ValueError):
        TaskMeasurement(duration_seconds=value)
    with pytest.raises(ValueError):
        TaskMeasurement(workspace_bytes=value)


@pytest.mark.parametrize("value", [-1, True, 21])
def test_worker_headroom_is_a_valid_part_of_fixed_overhead(value):
    data = measurements()  # Twenty bytes of total fixed overhead.
    data.metadata["external_headroom_bytes"] = value
    with pytest.raises(ValueError):
        apply_measurements(program(), data)


def test_measured_program_reads_legacy_evidence_without_changing_program_identity():
    measured = apply_measurements(program(), measurements())
    previous = measured.to_dict()
    previous["profiles"] = previous.pop("measurements")
    restored = MeasuredProgram.from_dict(
        previous, payloads=measured._archive_payloads()
    )
    assert restored.program.digest == measured.program.digest
    assert restored.to_dict() == measured.to_dict()
    with pytest.raises(ValueError, match="duplicate measurement"):
        MeasuredProgram.from_dict({**previous, "measurements": {}})
