"""Real CPU schedules and admission from synthetic, explicitly static captures."""

import json
import subprocess
import sys
import zipfile
from dataclasses import replace

import pytest

from engine_tests.fixtures.component_operations import components
from engine_tests.offline._example import communication
from engine_tests.offline.test_forward_instances import captured_forward
from engine_tests.training.test_allocation_coverage import certify, compiler_fixture
from engine_tests.training.test_measurement_reuse import REUSE
from engine_tests.training.test_preparation_templates import inventory
from engine_tests.training.test_setup_resolution import installed
from localmotion import Measurements, TaskMeasurement, apply_measurements, plan_training
from localmotion.artifacts._values import plain
from localmotion.errors import PlanInfeasibleError
from localmotion.parallelism import InputFieldPlacement, InputPlacement, Parallelism
from localmotion.schema import MEASUREMENT_SCENARIO
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.allocations.events import (
    TaskAllocationEvent,
    TaskAllocationOperation,
)
from localmotion.task.layout import reconcile_compiled_task_layout
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import (
    OutputView,
    StorageRoot,
    StorageRootKind,
    TaskStorageContract,
)
from localmotion.training.components import ModelBuild, ModelReferenceComponent
from localmotion.training.preparation import setup
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.cost_evidence import (
    communication_edits,
    measurement_edits,
)
from localmotion.training.preparation.artifacts.measurement_export import (
    export_measurements,
)
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.offline import executable
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.offline.plans import LocalPlans
from localmotion.training.preparation.offline.reconciliation import (
    reconcile_local_plans,
)
from localmotion.training.preparation.phases import job
from localmotion.training.preparation.planning.selection import select_family
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import BatchConfig, Memory, Weights
from localmotion_client.preparation import BuildCandidates, PlanningOptions


@pytest.fixture
def measured(tmp_path, monkeypatch, request):
    ranks = getattr(request, "param", 1)
    ranks, capacity = (ranks, 4 * ranks) if isinstance(ranks, int) else ranks
    fields = inventory().layouts.setup.context.schema.fields
    inv = inventory(
        global_batch=BatchConfig(limits={"max_examples": capacity}),
        operations={"forward": ["predictions"]},
        build_candidates=BuildCandidates(
            parallelism=[
                Parallelism(
                    ranks_per_replica=ranks,
                    inputs=InputPlacement.independent(
                        ranks,
                        fields=[InputFieldPlacement(tuple(f.path)) for f in fields],
                    ),
                )
            ],
            microbatch_sizes=[4],
        ),
        planning=PlanningOptions(microbatch_counts=[1, 2]),
        external_headroom_bytes=0,
    )
    root = tmp_path / "measured"
    root.mkdir()
    job.PreparationJob((), inv.layouts.setup.config).save(root / job.JOB_NAME)
    monkeypatch.setattr(job, "load_registry", lambda _: installed())
    storage = TaskStorageContract.build(
        (StorageRoot(0, StorageRootKind.FRESH, None, "result", "fixture", 0, 16),),
        tuple(
            OutputView(
                i, 0, 0, size, (size // 4,), (1,), "torch.float32", "torch.strided"
            )
            for i, size in enumerate((16, 8))
        ),
        (),
    )
    trace = (
        TaskAllocationEvent(
            0, TaskAllocationOperation.ALLOCATE, 16, 16, (0, 1), (0, 0)
        ),
    )
    measurement = TaskObservation(
        1000, 0, 0, (), (1000,), "static fixture", allocation_trace=trace
    )
    memory = {
        "memory_kind": "static",
        "duration_kind": "measured",
        "allocation_trace": [row.to_dict() for row in trace],
        "allocation_contract": TaskAllocationContract.capture(trace, storage).to_dict(),
        "compiled_layout": reconcile_compiled_task_layout(
            storage, measurement
        ).identity(),
        "output_input_bindings": [],
        "off_device_output_leaves": [],
    }
    for key, template in inv.templates.items():
        original = captured_forward()
        bindings = plain(original.bindings)
        # This CPU fixture uses fully replicated model storage on each worker.
        bindings["weight_shards"] = {}
        bindings.pop("transient_outputs")
        bindings["entrypoints"][0]["storage_handoffs"] = []
        bindings.update(
            {
                "manifests": {
                    "input": {
                        "storage_contract": storage.to_dict(),
                        "root_allocations": [{"root_id": 0, "requested_bytes": 16}],
                    }
                },
                "preparation_template": template.signature(),
                MEASUREMENT_SCENARIO: template.signature()["scenario"],
                "compiler_memory": {
                    "input": compiler_fixture(template).bindings["compiler_memory"][
                        "update_impl"
                    ]
                },
            }
        )
        program = certify(
            template,
            replace(
                original,
                tasks=tuple(replace(task, mutations=()) for task in original.tasks),
                bindings=bindings,
                parallelism=inv.layouts.setup.context.parallelism,
            ),
        )
        source = apply_measurements(
            program,
            Measurements(
                tasks={
                    d.measurement_key: TaskMeasurement(
                        1e-6 if d.measurement_key == "input" else 0,
                        0,
                        metadata=memory
                        if d.measurement_key == "input"
                        else {
                            "memory_kind": "static",
                            "duration_kind": "measured",
                        },
                    )
                    for d in program.task_definitions
                },
                fixed_device_bytes=0,
                metadata={
                    "memory_kind": "static",
                    "preparation_template": key,
                    "measurement_scenario": template.signature()["scenario"],
                    "measurement_options": (
                        inv.layouts.setup.config.preparation.measurement.to_dict()
                    ),
                    "external_headroom_bytes": (
                        inv.layouts.setup.config.preparation.external_headroom_bytes
                    ),
                },
            ),
        )
        program.save(root / "programs" / f"{key}.lm")
        for stage in ("measured", "calibrated"):
            source.save(root / stage / f"{key}.lm")
        communication().save(root / "communication" / f"{key}.lm")
    path = export_measurements(
        root, tmp_path / "measured.zip", max_disk_bytes=16 << 20, max_files=100
    )
    inputs = PlanningInputs.load(path)
    config = replace(
        inputs.config,
        memory=Memory(3, 1),
        preparation=replace(inputs.config.preparation, reuse=REUSE),
    )
    target = capture_inventory(
        prepare_layouts(resolve_training(installed(), config=config))
    )
    return root, path, inputs, target


@pytest.mark.parametrize("measured", [2], indirect=True)
def test_executable_replan_preserves_measured_sources_across_revisions(
    measured, monkeypatch, tmp_path
):
    _, archive, inputs, _ = measured
    config = inputs.config
    current = (
        replace(config.engine_source, digest="a" * 64),
        replace(config.client_source, digest="b" * 64),
    )
    monkeypatch.setattr(setup, "setup_sources", lambda: current)
    registry = installed(
        model_source=replace(config.component_sources["model"], digest="c" * 64)
    )
    monkeypatch.setattr(executable, "load_registry", lambda _: registry)
    monkeypatch.chdir(tmp_path)
    archive.rename("measurements.lm")
    destination = plan_training(report="plans.html", workers=1)
    assert destination == tmp_path / "plans.lm"
    assert (tmp_path / "plans.html").is_file()
    bundle = TrainingBundle.load(destination)
    assert bundle.config == config
    assert {key: source.digest for key, source in bundle.sources.items()} == {
        key: source.digest for key, source in inputs.sources.items()
    }
    assert set(bundle.recheck(registry).plans) == {0, 1}


def test_pretrained_planning_and_schedule_checks_never_open_weights(
    measured, monkeypatch, tmp_path
):
    root, _, inputs, _ = measured
    registry = installed()
    source = inputs.config.component_sources["model"]
    opened = []

    def pin(model):
        opened.append(model.initialize.reference)
        return model

    resolver = ModelReferenceComponent("external/reference@1", lambda _: True, pin)
    registry.add_model_reference(resolver, source=source)
    weights = Weights.pretrained("/worker-only/model", revision="a" * 40)
    config = replace(
        inputs.config,
        model=replace(inputs.config.model, initialize=weights),
        reference_component=resolver.id,
        component_sources={**inputs.config.component_sources, "reference": source},
    )
    monkeypatch.setattr(job, "load_registry", lambda _: registry)
    job.PreparationJob((), config).save(root / job.JOB_NAME)
    archive = export_measurements(
        root, tmp_path / "pinned.lm", max_disk_bytes=16 << 20, max_files=100
    )
    opened.clear()
    monkeypatch.setattr(executable, "load_registry", lambda _: registry)
    destination = plan_training(
        archive,
        tmp_path / "plans.lm",
        global_batch=BatchConfig(limits={"max_examples": 8}),
        workers=1,
    )
    bundle = TrainingBundle.load(destination)
    assert bundle.config.model.initialize == weights
    assert bundle.recheck(registry).plans
    assert opened == []
    setup.resolve_plan_setup(registry, bundle.config)
    assert opened == [weights.reference]


@pytest.mark.parametrize("measured", [2], indirect=True)
def test_legacy_measurement_replans_multiple_batches_on_the_original_rank_programs(
    measured, monkeypatch, tmp_path
):
    _, archive, inputs, _ = measured
    registry = installed()
    monkeypatch.setattr(executable, "load_registry", lambda _: registry)
    batches = [BatchConfig(limits={"max_examples": n}) for n in (16, 32)]
    saved = plan_training(
        archive, tmp_path / "plans.lm", global_batch=batches, workers=1
    )
    bundle = TrainingBundle.load(saved)
    assert bundle.config.batches == tuple(batches)
    assert bundle.config.capture_geometry.batches == inputs.config.batches
    assert {k: p.digest for k, p in bundle.sources.items()} == {
        k: p.digest for k, p in inputs.sources.items()
    }
    family = bundle.recheck(registry)
    (rows,) = family.families.values()
    for batch, rounds in enumerate((2, 4)):
        assert (
            max(row.source.layout.candidate.count for row in rows if row.batch == batch)
            == rounds
        )
    assert set(family.plans) == {0, 1}
    short = [row for row in rows if row.source.layout.candidate.count == 1]
    assert short
    with pytest.raises(PlanInfeasibleError, match="requested global_batch"):
        select_family(family.inventory, short, family.plans, (), max_family_attempts=4)


def test_executable_replan_rejects_incompatible_installed_capture(
    measured, monkeypatch, tmp_path
):
    _, archive, _, _ = measured
    model = replace(
        components()[0].component,
        build=lambda config, _: ModelBuild({"num_classes": config.num_classes + 1}),
    )
    monkeypatch.setattr(executable, "load_registry", lambda _: installed(model=model))
    destination = tmp_path / "plans.lm"
    with pytest.raises(ValueError, match="exactly the capture inventory"):
        plan_training(archive, destination, workers=1)
    assert not destination.exists()


def changed_measurements(inputs):
    result = {key: source.measurements for key, source in inputs.sources.items()}
    for measurements in result.values():
        measurement = measurements.tasks["input"]
        measurements.tasks["input"] = replace(
            measurement,
            duration_seconds=measurement.duration_seconds * 3,
            metadata={**measurement.metadata, "duration_kind": "estimated"},
        )
    return result


def test_local_planning_can_select_pretrained_weights_without_new_measurements(
    measured,
):
    root, _, inputs, target = measured
    config = target.layouts.setup.config
    source = config.component_sources["model"]
    registry = installed()
    registry.add_model_reference(
        ModelReferenceComponent("external/reference@1", lambda _: True, lambda m: m),
        source=source,
    )
    config = replace(
        config,
        model=replace(
            config.model,
            initialize=Weights.pretrained("fixture/model", revision="a" * 40),
        ),
        reference_component="external/reference@1",
        component_sources={**config.component_sources, "reference": source},
    )
    proposal = inputs.plan(config=config)
    inventory = capture_inventory(
        prepare_layouts(resolve_training(registry, config=config))
    )
    bundle, _ = reconcile_local_plans(proposal, root, inventory)
    assert bundle.config.model.initialize == config.model.initialize
    assert bundle.recheck(registry).coverage
    assert all(
        value.program.digest == inputs.sources[key].program.digest
        for key, value in bundle.sources.items()
    )


@pytest.mark.parametrize("measured", [1, 2], indirect=True)
def test_local_cpu_plans_roundtrip_and_reconcile_original_memory_without_binaries(
    measured, tmp_path
):
    root, _, inputs, target = measured
    config = target.layouts.setup.config
    measurements = changed_measurements(inputs)
    comm = {
        key: replace(
            value,
            fetch_bytes_per_second=value.fetch_bytes_per_second / 2,
            metadata={**value.metadata, "timing_kind": "estimated"},
        )
        for key, value in inputs.communication.items()
    }
    proposal = inputs.plan(config=config, measurements=measurements, communication=comm)
    ref = proposal.write(tmp_path / "local.lm")
    with zipfile.ZipFile(tmp_path / "local.lm") as archive:
        assert set(archive.namelist()) == {"manifest.json", "artifact.bin"}
        assert not json.loads(archive.read("manifest.json"))["blobs"]
    assert ref.media_type == "application/vnd.localmotion.local-plans+zip"
    restored = LocalPlans.load(tmp_path / "local.lm")
    previous = proposal.to_dict()
    previous["profiles"] = previous.pop("measurements")
    assert LocalPlans.from_dict(previous).to_dict() == restored.to_dict()
    bundle, edits = reconcile_local_plans(restored, root, target)
    assert edits and all(
        row["tasks"] and row["communication"] for row in edits.values()
    )
    prepared = bundle.recheck(installed())
    assert prepared.coverage
    for rank, plans in bundle.plans.items():
        assert plans.keys() == bundle.plans[0].keys()
        for candidates in prepared.families.values():
            for row in candidates:
                assert row.workers[rank] == row.workers[0]
    assert not set(proposal.plans) & bundle.plans[0].keys()
    for key, source in bundle.sources.items():
        assert source.program.digest == inputs.sources[key].program.digest
        assert source.fixed_device_bytes == inputs.sources[key].fixed_device_bytes
        assert source.task_measurements["input"].duration_seconds == 3e-6
    assert all(
        source.task_measurements["input"].duration_seconds == 1e-6
        for source in inputs.sources.values()
    )


@pytest.mark.parametrize("measured", [(2, 16)], indirect=True)
def test_local_shared_plans_decode_and_validate_once_without_sharing_mutable_values(
    measured, tmp_path, monkeypatch
):
    from localmotion.training.preparation.artifacts import (
        validation as bundle_validation,
    )

    root, _, inputs, target = measured
    proposal = inputs.plan(config=target.layouts.setup.config)
    assert len(proposal.plans) == 4
    assert len({id(value) for value in proposal.plans.values()}) == 2
    proposal.write(tmp_path / "shared.lm")
    restored = LocalPlans.load(tmp_path / "shared.lm")
    assert len({id(value) for value in restored.plans.values()}) == 2
    bundle, edits = reconcile_local_plans(restored, root, target)
    assert not edits
    assert len({id(p) for ps in bundle.plans.values() for p in ps.values()}) == 2
    validate = bundle_validation.validate_plan
    checked = []

    def check(*args):
        checked.append(args[-1])
        return validate(*args)

    monkeypatch.setattr(bundle_validation, "validate_plan", check)
    assert bundle.recheck(installed()).coverage
    assert len(checked) == 2

    # A caller can edit one proposed rank independently. A changed schedule must
    # not acquire another rank's validation just because they once shared a Plan.
    value = restored.to_dict()
    name = next(iter(restored.plans))
    duplicate = next(
        key
        for key, row in restored.plans.items()
        if key != name and row is restored.plans[name]
    )
    changed = value["plans"][name]["measured_program"]["program"]
    original = value["plans"][duplicate]["measured_program"]["program"]["name"]
    changed["name"] = "changed rank-local computation"
    assert value["plans"][duplicate]["measured_program"]["program"]["name"] == original
    assert restored.plans[name]["measured_program"]["program"]["name"] == original
    damaged, _ = reconcile_local_plans(LocalPlans.from_dict(value), root, target)
    with pytest.raises(ValueError, match="source operation"):
        damaged.recheck(installed())


@pytest.mark.parametrize(
    "damage",
    [
        "workspace",
        "provenance",
        "fixed",
        "kind",
        "task",
        "code",
        "pool",
        "schedule",
        "candidate",
        "missing",
    ],
)
def test_server_rejects_tampered_local_proposals_before_worker_admission(
    measured, damage
):
    root, _, inputs, target = measured
    proposal = inputs.plan(config=target.layouts.setup.config)
    value = proposal.to_dict()
    key = next(iter(value["measurements"]))
    measurement = value["measurements"][key]
    plan = next(iter(value["plans"].values()))
    if damage == "workspace":
        measurement["tasks"]["input"]["workspace_bytes"] += 1
    elif damage == "provenance":
        measurement["tasks"]["input"]["metadata"]["memory_kind"] = "estimated"
    elif damage == "fixed":
        measurement["fixed_device_bytes"] += 1
    elif damage == "kind":
        measurement["tasks"]["input"]["duration_seconds"] *= 2
    elif damage == "task":
        measurement["tasks"]["input"]["compatibility_digest"] = "changed"
    elif damage == "code":
        plan["measured_program"]["program"]["executables"]["input"] = "a" * 64
    elif damage == "pool":
        plan["measured_program"]["program"]["alias_groups"][0]["size_bytes"] *= 2
    elif damage == "schedule":
        plan["timeline"]["makespan_ns"] += 1
    elif damage == "candidate":
        value["candidates"] = ["a" * 64]
    elif damage == "missing":
        value["plans"].pop(next(iter(value["plans"])))
    with pytest.raises((ValueError, KeyError)):
        bundle, _ = reconcile_local_plans(LocalPlans.from_dict(value), root, target)
        bundle.recheck(installed())


def test_cpu_planning_needs_no_framework_catalog_or_component_factory(
    measured, tmp_path
):
    _, path, _inputs, target = measured
    config = tmp_path / "config.json"
    config.write_text(json.dumps(target.layouts.setup.config.to_dict()))
    code = """
import json, sys
for name in ('torch', 'triton', 'mlops', 'localmotion_workloads'):
    sys.modules[name] = None
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion_client.protocol.training import ResolvedTraining
inputs = PlanningInputs.load(sys.argv[1])
config = ResolvedTraining.from_dict(json.load(open(sys.argv[2])))
proposal = inputs.plan(config=config)
assert proposal.candidates
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path), str(config)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_cost_changes_cannot_relabel_memory_or_collective_geometry(measured):
    _, _, inputs, target = measured
    key = next(iter(inputs.sources))
    source = inputs.sources[key].measurements
    altered = source.merge()
    altered.setup["device"] = "another"
    with pytest.raises(ValueError, match="setup"):
        measurement_edits(source, altered)
    original = inputs.communication[key]
    with pytest.raises(ValueError, match="evidence"):
        communication_edits(original, replace(original, topology={"other": (0,)}))
    with pytest.raises(ValueError, match="labeled estimated"):
        communication_edits(original, replace(original, fetch_bytes_per_second=1))
    config = target.layouts.setup.config
    with pytest.raises(ValueError, match="different exported"):
        inputs.plan(
            config=replace(
                config,
                preparation=replace(
                    config.preparation,
                    planning=replace(
                        config.preparation.planning, microbatch_counts=[3]
                    ),
                ),
            )
        )


def test_portable_timing_scenario_survives_service_admission(measured, tmp_path):
    from localmotion_client import OverlapRates, TransferRates

    root, _, inputs, target = measured
    config = target.layouts.setup.config
    scenario = TransferRates(
        "test", fetch_gib_per_second=8, overlap=OverlapRates(compute=0.9)
    )
    original = {k: v.to_dict() for k, v in inputs.communication.items()}
    proposal = inputs.plan(config=config, communication=scenario)
    proposal.write(tmp_path / "proposal.lm")
    restored = LocalPlans.load(tmp_path / "proposal.lm")
    bundle, edits = reconcile_local_plans(restored, root, target)
    assert bundle.recheck(installed()).coverage
    assert edits and all(
        "timing_scenario" in v["communication"] for v in edits.values()
    )
    assert original == {k: v.to_dict() for k, v in inputs.communication.items()}


def test_service_search_passes_same_timing_to_spawned_cpu_workers(measured):
    from localmotion.training.preparation.phases import operations
    from localmotion_client import TransferRates

    root, _, inputs, _ = measured
    scenario = TransferRates("host", fetch_gib_per_second=9)
    config = replace(
        inputs.config,
        memory=Memory(3, 1),
        preparation=replace(
            inputs.config.preparation,
            planning=replace(
                inputs.config.preparation.planning, communication=scenario, workers=1
            ),
        ),
    )
    job.PreparationJob((), config).save(root / job.JOB_NAME)
    operations.plan(root)
    bundle = TrainingBundle.load(root / operations.BUNDLE_NAME)
    for plans in bundle.plans.values():
        for plan in plans.values():
            assert plan.communication_info.fetch_bytes_per_second == 9 * 2**30
    for key, info in inputs.communication.items():
        assert type(info).load(root / "communication" / f"{key}.lm") == info
