"""Task reuse preserves implementation, physical evidence and rank agreement."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from localmotion import Measurements, TaskMeasurement, TaskMeasurementCache
from localmotion.artifacts import TaskDefinition
from localmotion.artifacts._values import digest
from localmotion.measurement.cache_identity import task_identities
from localmotion.measurement.session import MeasurementSession
from localmotion.schema import MEASUREMENT_SCENARIO, TASK_FORM_KEY
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.layout import reconcile_compiled_task_layout
from localmotion.task.measurement_options import MeasurementOptions
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import TaskStorageContract


@pytest.fixture
def evidence():
    storage = TaskStorageContract.build((), (), ())
    contract = TaskAllocationContract.capture((), storage)
    measurement = TaskObservation(
        runtime_ns=1000,
        workspace_requested_bytes=0,
        workspace_charged_bytes=0,
        workspace_extent_bytes=(),
        samples_ns=(1000,),
        provenance="fixture",
        allocation_trace=(),
        allocation_contract=contract,
    )
    manifest = {"storage_contract": storage.to_dict(), "root_allocations": []}
    measurement = TaskMeasurement(
        1e-6,
        0,
        "implementation-v1",
        metadata={
            "duration_kind": "measured",
            "memory_kind": "measured",
            "allocation_trace": [],
            "allocation_contract": contract.to_dict(),
            "output_input_bindings": [],
            "off_device_output_leaves": [],
            "compiled_layout": reconcile_compiled_task_layout(
                storage, measurement
            ).identity(),
            "samples_seconds": [1e-6] * 5,
            "warmup_persistent_bytes": [],
        },
    )
    return manifest, measurement


def test_persistent_reuse_validates_evidence_and_sampling(tmp_path, evidence):
    manifest, measurement = evidence
    identity = {"implementation": measurement.compatibility_digest}
    cache = TaskMeasurementCache(tmp_path)
    assert cache.get(identity, manifest, minimum_samples=3) is None
    assert cache.put(identity, manifest, measurement, 128)
    cold = TaskMeasurementCache(tmp_path)
    hit = cold.get(identity, manifest, minimum_samples=3)
    assert hit.measurement == measurement and hit.external_device_bytes == 128
    assert cold.get(identity, manifest, minimum_samples=6) is None
    extended = replace(
        measurement, metadata={**measurement.metadata, "samples_seconds": [1e-6] * 6}
    )
    cold.put(identity, manifest, extended, 128)
    assert (
        TaskMeasurementCache(tmp_path).get(identity, manifest, minimum_samples=6)
        is not None
    )
    assert (
        cold.get({"implementation": "different kernel"}, manifest, minimum_samples=3)
        is None
    )
    path = next(cold.store.task_measurements.rglob("measurement.json"))
    data = json.loads(path.read_text())
    data["measurement"]["task"]["workspace_bytes"] = 10
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="corrupt"):
        TaskMeasurementCache(tmp_path).get(identity, manifest, minimum_samples=3)


def test_refresh_reuses_new_sweep_measurements_and_read_only_never_writes(
    tmp_path, evidence
):
    manifest, measurement = evidence
    identity = {"implementation": measurement.compatibility_digest}
    old = TaskMeasurementCache(tmp_path)
    old.put(identity, manifest, measurement, 100)
    refresh = TaskMeasurementCache(tmp_path, mode="refresh")
    assert refresh.get(identity, manifest, minimum_samples=3) is None
    refresh.put(identity, manifest, replace(measurement, duration_seconds=2e-6), 200)
    assert (
        refresh.get(identity, manifest, minimum_samples=3).external_device_bytes == 200
    )
    assert (
        TaskMeasurementCache(tmp_path)
        .get(identity, manifest, minimum_samples=3)
        .measurement.duration_seconds
        == 2e-6
    )
    read_only = TaskMeasurementCache(tmp_path / "read-only", mode="reuse")
    read_only.put(identity, manifest, measurement, 100)
    assert read_only.get(identity, manifest, minimum_samples=3) is not None
    assert not read_only.store.task_measurements.exists()


def test_lazy_allocations_unknown_fixed_memory_and_invalid_layout_are_not_cached(
    tmp_path, evidence
):
    manifest, measurement = evidence
    identity = {"implementation": measurement.compatibility_digest}
    cache = TaskMeasurementCache(tmp_path)
    retained = replace(
        measurement, metadata={**measurement.metadata, "warmup_persistent_bytes": [256]}
    )
    assert not cache.put(identity, manifest, retained, 100)
    assert not cache.put(identity, manifest, measurement, None)
    invalid = replace(
        measurement, metadata={**measurement.metadata, "compiled_layout": {}}
    )
    with pytest.raises(ValueError, match="physical layout differs"):
        cache.put(identity, manifest, invalid, 100)
    assert not cache.store.task_measurements.exists()


def fixture_program(manifest):
    component = {TASK_FORM_KEY: "task", "inputs": [], "outputs": []}
    program = SimpleNamespace(
        task_definitions=(TaskDefinition("task", "implementation-v1"),),
        bindings={
            "training_templates": [[]],
            "optimizer_templates": [component],
            "task_inputs": {"task": {"count": 0}},
            "manifests": {"task": manifest},
        },
        setup={"gpu": "fixture"},
        resources={},
    )
    return program, [{"optimizer": component}]


def test_identity_uses_finalized_code_inputs_and_policy_but_not_capture_timer(evidence):
    manifest, _ = evidence
    program, jobs = fixture_program(manifest)
    options = MeasurementOptions()

    def key():
        return digest(task_identities(program, jobs, options=options, environment={}))

    baseline = key()
    program.bindings["manifests"]["task"]["contract_capture_ns"] = 100
    assert key() == baseline
    options = replace(options, minimum_samples=5)
    assert key() == baseline
    program.task_definitions = (TaskDefinition("task", "different-selected-kernel"),)
    assert key() != baseline
    program.task_definitions = (TaskDefinition("task", "implementation-v1"),)
    program.bindings["task_inputs"]["task"]["static_values"] = [[0, 1]]
    assert key() != baseline


def test_representative_scenario_separates_otherwise_compatible_measurements(evidence):
    program, jobs = fixture_program(evidence[0])

    def key():
        return digest(task_identities(program, jobs, options=None, environment={}))

    ordinary = key()
    program.bindings[MEASUREMENT_SCENARIO] = {"typical": {"length": 1024}}
    short = key()
    program.bindings[MEASUREMENT_SCENARIO] = {"typical": {"length": 8192}}
    assert len({ordinary, short, key()}) == 3


@pytest.mark.parametrize("peer_has_hit", [False, True])
def test_collective_reuse_intersects_hits_before_restoring_tasks(
    tmp_path, evidence, peer_has_hit
):
    manifest, measurement = evidence
    program, jobs = fixture_program(manifest)
    cache = TaskMeasurementCache(tmp_path)
    restored = []
    groups = SimpleNamespace(
        logical_rank=0,
        topology={"node0": [0, 1]},
        assignment=SimpleNamespace(logical_by_worker=(0, 1)),
        check=lambda error: error is None or pytest.fail(error),
        gather=lambda hits: [
            hits,
            hits if isinstance(hits, bool) or peer_has_hit else [],
        ],
    )
    # Exercise the actual selection logic without a GPU/context constructor.
    session = object.__new__(MeasurementSession)
    session.program, session.cache, session.groups = program, cache, groups
    session.cache_allowed = True
    session.options = MeasurementOptions()
    session.streams = SimpleNamespace(description=[])
    session.measurements, session.external = Measurements(), 10
    session.cache_hits, session.cache_misses = [], []
    session.function = restored.append
    session.reuse(jobs)
    cache.put(session.cache_identities["task"], manifest, measurement, 1234)
    session.reuse(jobs)
    assert restored == (["task"] if peer_has_hit else [])
    assert list(session.measurements.tasks) == restored
    assert session.external == (1234 if peer_has_hit else 10)
    assert session.cache_misses == ([] if peer_has_hit else ["task"])


def test_peer_input_override_disables_reuse_on_every_rank(tmp_path):
    session = object.__new__(MeasurementSession)
    session.cache, session.cache_allowed = TaskMeasurementCache(tmp_path), True
    session.groups = SimpleNamespace(
        gather=lambda enabled: [enabled, False],
        check=lambda error: error is None or pytest.fail(error),
    )
    session.reuse([])
    assert session.cache is None
