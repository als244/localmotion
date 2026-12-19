"""Saved capability inventory is strict; native execution is qualified separately."""

import hashlib
import json
import subprocess
import sys
import zipfile
from dataclasses import replace
from unittest.mock import patch

import pytest

from engine_tests.offline._example import communication, measured, options
from engine_tests.training.test_allocation_coverage import certify, compiler_fixture
from engine_tests.training.test_preparation_templates import inventory
from engine_tests.training.test_setup_resolution import installed
from localmotion import MemoryBudgets, plan_program
from localmotion.artifacts._values import plain
from localmotion.artifacts.collection import write_variants
from localmotion.parallelism import InputFieldPlacement, InputPlacement, Parallelism
from localmotion.planning.shared import SharedMemory
from localmotion.serialization import tables
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.components import ModelReferenceComponent
from localmotion.training.preparation import setup
from localmotion.training.preparation.artifacts import validation as bundle_validation
from localmotion.training.preparation.artifacts.bundle import (
    TrainingBundle,
    read_saved_plan_config,
)
from localmotion.training.preparation.artifacts.manifest import manifest
from localmotion.training.preparation.planning import family
from localmotion.training.preparation.planning import selection as family_selection
from localmotion.training.preparation.planning.identity import (
    candidate_identity,
    execution_names,
)
from localmotion.training.preparation.planning.records import (
    PlannedCandidate,
    PreparedPlans,
)
from localmotion.training.preparation.planning.selection import (
    certificate,
    joint_memory,
)
from localmotion_client import BatchConfig, Weights
from localmotion_client.inputs.coverage_bounds import CoverageError
from localmotion_client.preparation import BuildCandidates, PlanningOptions


@pytest.fixture
def saved_family(monkeypatch):
    return make_bundle(monkeypatch)


def make_bundle(monkeypatch, **settings):
    # This static CPU fixture admits a 100-byte device and has no CUDA overhead.
    settings = {**settings, "external_headroom_bytes": 0}
    prepared = inventory(**settings)
    base = measured()
    measurement = prepared.layouts.setup.config.preparation.measurement.to_dict()
    sources = {
        key: replace(
            base,
            program=certify(template, compiler_fixture(template)),
            task_measurements={
                key: replace(p, metadata={"memory_kind": "static"})
                for key, p in base.task_measurements.items()
            },
            metadata={
                "memory_kind": "static",
                "preparation_template": key,
                "measurement_scenario": template.signature()["scenario"],
                "measurement_options": measurement,
                "external_headroom_bytes": (
                    prepared.layouts.setup.config.preparation.external_headroom_bytes
                ),
            },
        )
        for key, template in prepared.templates.items()
    }
    native = plan_program(
        base,
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=communication(),
        search_options=options(),
    )
    checked = []
    # Only native schedule/placement validation is substituted. Source pins,
    # operation dependencies, layouts and constructive coverage stay real.
    monkeypatch.setattr(
        bundle_validation, "validate_plan", lambda *args: checked.append(args[1])
    )
    monkeypatch.setattr(
        family_selection,
        "shared_memory",
        lambda primary, additional: SharedMemory({}, {}, 0, 80, 64),
    )

    def no_search(*args, **kwargs):
        pytest.fail("saved bundle invoked planning search")

    monkeypatch.setattr(family, "plan_program", no_search)
    rows, proofs = {}, {}
    plans = {
        rank: {}
        for rank in range(prepared.layouts.setup.context.parallelism.world_size)
    }
    for key, candidates in prepared.families.items():
        for source in candidates:
            if (key, source.layout.candidate.batch) in proofs:
                continue
            ordering = (
                None
                if key.operation == "forward"
                else StepDataOrdering.depth_first(source.workers[0].main.count)
            )
            worker = execution_names(source, ordering)
            candidate = PlannedCandidate(
                candidate_identity(source, ordering),
                source,
                ordering,
                dict.fromkeys(source.workers, worker),
                native.timeline.makespan_ns / 1e9,
            )
            try:
                proof = certificate(prepared, candidate)
            except CoverageError:
                continue
            for rank in source.workers:
                for name in worker.members():
                    plans[rank][name] = native
            rows[key] = (*rows.get(key, ()), candidate)
            proofs[key, candidate.batch] = proof
    selected, memory = joint_memory([c for rows in rows.values() for c in rows], plans)
    result = PreparedPlans(prepared, rows, selected, proofs, memory, (), 1)
    bundle = TrainingBundle.from_prepared(result, sources)
    checked.clear()
    return bundle, checked


@pytest.fixture
def two_rank_family(monkeypatch):
    fields = inventory().layouts.setup.context.schema.fields
    return make_bundle(
        monkeypatch,
        build_candidates=BuildCandidates(
            parallelism=[
                Parallelism.dp(
                    num_replicas=2,
                    inputs=InputPlacement.independent(
                        2, fields=[InputFieldPlacement(tuple(f.path)) for f in fields]
                    ),
                    min_shard_bytes=0,
                )
            ]
        ),
    )


def test_bundle_reconstructs_shared_names_and_rejects_rank_local_renaming(
    two_rank_family,
):
    bundle, checked = two_rank_family
    restored = bundle.recheck(installed())
    assert restored.plans[0].keys() == restored.plans[1].keys()
    assert len(checked) == len(bundle.plans[0])
    metadata = plain(bundle.metadata)
    metadata["candidates"][0]["workers"][1]["main"] = "renamed-local-plan"
    with pytest.raises(ValueError, match="Plan identities"):
        replace(bundle, metadata=metadata).recheck(installed())
    first = next(iter(bundle.plans[1]))
    renamed = dict(bundle.plans[1])
    renamed["d" * 64] = renamed.pop(first)
    with pytest.raises(ValueError, match="required worker Plan"):
        replace(bundle, plans={0: bundle.plans[0], 1: renamed}).recheck(installed())


def test_shared_plan_archive_accounts_for_one_schedule_per_owner_group(
    two_rank_family, tmp_path
):
    bundle, _ = two_rank_family
    archive = tmp_path / "plans.lm"
    bundle.save(archive)
    with zipfile.ZipFile(archive) as source:
        data = source.read("artifact.bin")
    grouped, _ = tables.decode(data, expanded_limit=16 << 30)
    assert grouped["version"] == 3
    assert len(grouped["shared_plans"]) == len(bundle.plans[0])
    assert all(row["ranks"] == [0, 1] for row in grouped["shared_plans"])
    legacy = dict(grouped, version=2)
    legacy["plans"] = [
        {"id": row["id"], "rank": rank, "value": row["value"]}
        for row in legacy.pop("shared_plans")
        for rank in row["ranks"]
    ]
    # A legitimate plan fits the limit once, but exceeds it if each worker
    # reference expands the entire schedule. Keep enforcing the bound.
    limit = len(json.dumps(grouped, separators=(",", ":")))
    tables.decode(data, expanded_limit=limit)
    with pytest.raises(ValueError, match="expanded size"):
        tables.decode(tables.encode(legacy), expanded_limit=limit)
    restored = TrainingBundle.load(archive)
    assert read_saved_plan_config(archive) == bundle.config
    assert restored.to_dict() == bundle.to_dict()
    assert all(restored.plans[0][k] is restored.plans[1][k] for k in bundle.plans[0])
    assert (
        TrainingBundle.from_dict(legacy, payloads=bundle._archive_payloads()).to_dict()
        == bundle.to_dict()
    )
    restored.recheck(installed())


def test_shared_plan_archive_keeps_distinct_plans_with_the_same_name(
    two_rank_family, tmp_path
):
    bundle, _ = two_rank_family
    key, original = next(iter(bundle.plans[0].items()))
    changed = replace(original, reserved_spill_bytes=1)
    other = "a" * 64
    bundle = replace(
        bundle,
        plans={0: {key: original, other: original}, 1: {key: changed, other: original}},
    )
    archive = tmp_path / "mixed.lm"
    bundle.save(archive)
    restored = TrainingBundle.load(archive)
    assert restored.to_dict() == bundle.to_dict()
    assert restored.plans[0][other] is restored.plans[1][other]
    assert restored.plans[0][key] is not restored.plans[1][key]


def test_shared_plan_archive_requires_unique_valid_owners(two_rank_family):
    bundle, _ = two_rank_family
    value = plain(bundle._archive_value())
    rows = value["shared_plans"]
    payloads = bundle._archive_payloads()
    for ranks in ([], [1, 0], [0, 0], [2], [False], "0"):
        malformed = {**rows[0], "ranks": ranks}
        with pytest.raises(ValueError, match="rank"):
            TrainingBundle.from_dict(
                {**value, "shared_plans": [malformed]}, payloads=payloads
            )
    with pytest.raises(ValueError, match="duplicate bundle Plan"):
        TrainingBundle.from_dict(
            {**value, "shared_plans": [*rows, rows[0]]}, payloads=payloads
        )


def test_bundle_keeps_every_explicit_batch_option(monkeypatch):
    bundle, _ = make_bundle(
        monkeypatch,
        global_batch=[BatchConfig(limits={"max_examples": n}) for n in (3, 4)],
        build_candidates=BuildCandidates(microbatch_sizes=[2, 3, 4]),
        planning=PlanningOptions(microbatch_counts=[1]),
    )
    restored = bundle.recheck(installed())
    assert len(restored.coverage) == 6
    metadata = plain(bundle.metadata)
    metadata["candidates"].pop()
    with pytest.raises(ValueError, match="every requested operation/batch"):
        replace(bundle, metadata=metadata).recheck(installed())


def test_bundle_roundtrip_preserves_all_dependencies_and_deduplicates_code(
    saved_family, tmp_path
):
    bundle, checked = saved_family
    path = tmp_path / "training.lm"
    bundle.save(path)
    restored = TrainingBundle.load(path)
    actual = restored.recheck(installed())
    assert restored.to_dict() == bundle.to_dict()
    assert manifest(actual) == plain(bundle.metadata)
    assert len(checked) == len(bundle.plans[0])
    assert len(restored.sources) < len(actual.inventory.templates)
    with zipfile.ZipFile(path) as archive:
        assert len([n for n in archive.namelist() if n.startswith("blobs/")]) == 1
    with pytest.raises(TypeError):
        restored.plans[0]["extra"] = next(iter(restored.plans[0].values()))
    assert "weights" not in restored.to_dict()


@pytest.mark.parametrize("kind", ["random", "pretrained", "artifact", "checkpoint"])
def test_saved_bundle_reuses_computation_with_different_initial_weights(
    saved_family, tmp_path, kind
):
    bundle, _ = saved_family
    registry = installed()
    weights = {
        "random": Weights.random(seed=123),
        "pretrained": replace(
            Weights.pretrained("fixture/model", revision="a" * 40),
            metadata={"files": [{"name": "weights", "checksum": "abc"}]},
        ),
        "artifact": Weights.artifact("uploaded-weights"),
        "checkpoint": None,
    }[kind]
    sources = dict(bundle.config.component_sources)
    reference = None
    if kind == "pretrained":
        reference = "external/reference@1"
        sources["reference"] = sources["model"]
        registry.add_model_reference(
            ModelReferenceComponent(reference, lambda _: True, lambda model: model),
            source=sources["reference"],
        )
    config = replace(
        bundle.config,
        model=replace(bundle.config.model, initialize=weights),
        reference_component=reference,
        component_sources=sources,
        origins={**bundle.config.origins, "model.config.num_classes": "explicit"},
    )
    rebound = bundle.with_initialization(config)
    assert rebound.config == config and bundle.config != config
    assert rebound.sources == bundle.sources and rebound.plans == bundle.plans
    path = tmp_path / "rebound.lm"
    rebound.save(path)
    restored = TrainingBundle.load(path)
    assert manifest(restored.recheck(registry)) == plain(bundle.metadata)
    # A pretrained bundle must also permit a new random source without retaining
    # resolver fields or altering any captured computation.
    assert rebound.with_initialization(bundle.config).config == bundle.config


@pytest.mark.parametrize(
    "change",
    [
        lambda c: replace(c, model=replace(c.model, config={"num_classes": 4})),
        lambda c: replace(
            c, objective=replace(c.objective, defaults={"temperature": 2.0})
        ),
        lambda c: replace(c, optimizer=replace(c.optimizer, defaults={"lr": 0.2})),
        lambda c: replace(c, memory=replace(c.memory, device_gib=3)),
        lambda c: replace(c, execution=replace(c.execution, seed=1337)),
        lambda c: replace(c, engine_source=replace(c.engine_source, digest="a" * 64)),
        lambda c: replace(c, client_source=replace(c.client_source, digest="b" * 64)),
        lambda c: replace(
            c,
            component_sources={
                **c.component_sources,
                "model": replace(c.component_sources["model"], digest="c" * 64),
            },
        ),
    ],
)
def test_saved_bundle_initializer_rebinding_rejects_other_changes(saved_family, change):
    bundle, _ = saved_family
    with pytest.raises(ValueError, match="saved Plans differ"):
        bundle.with_initialization(change(bundle.config))


def test_saved_plan_replays_across_compatible_source_revisions(
    saved_family, monkeypatch, tmp_path
):
    bundle, _ = saved_family
    path = tmp_path / "plans.lm"
    bundle.save(path)
    current = (
        replace(bundle.config.engine_source, digest="a" * 64),
        replace(bundle.config.client_source, digest="b" * 64),
    )
    monkeypatch.setattr(setup, "setup_sources", lambda: current)
    restored = TrainingBundle.load(path)
    model_source = replace(bundle.config.component_sources["model"], digest="c" * 64)
    registry = installed(model_source=model_source)
    family = restored.recheck(registry)
    assert manifest(family) == plain(bundle.metadata)
    live = family.inventory.layouts.setup
    assert live.config == bundle.config
    assert live.initialization_config.component_sources["model"] == model_source
    from localmotion.training.worker.frozen import validate_base
    from localmotion_client.protocol.checkpoints import FrozenBase

    live_config = live.initialization_config
    saved_base = FrozenBase(live.config.model, bundle.config.component_sources["model"])
    strict_config = replace(
        live_config,
        execution=replace(live_config.execution, verify_restore_model_code=True),
    )
    validate_base(saved_base, live_config)
    validate_base(FrozenBase(live.config.model, model_source), strict_config)
    with pytest.raises(ValueError, match="model code differs"):
        validate_base(saved_base, strict_config)
    with pytest.raises(ValueError, match="source identity changed"):
        setup.resolve_training(registry, config=restored.config)
    monkeypatch.setattr(
        setup,
        "setup_sources",
        lambda: (bundle.config.engine_source, bundle.config.client_source),
    )
    with pytest.raises(ValueError, match="model component source changed"):
        setup.resolve_training(registry, config=restored.config)


def test_saved_bundle_allows_run_options_and_reads_config_without_blobs(
    saved_family, tmp_path
):
    bundle, _ = saved_family
    run_config = replace(
        bundle.config,
        execution=replace(
            bundle.config.execution,
            profiler={"start_step": 1, "num_steps": 2, "gpu_metrics": False},
            verify_restore_model_code=True,
        ),
    )
    rebound = bundle.with_initialization(run_config)
    assert rebound.config.execution == run_config.execution
    archive = tmp_path / "plans.lm"
    rebound.save(archive)
    assert read_saved_plan_config(archive) == run_config


def test_config_and_bundle_readers_forward_the_saved_plan_metadata_limit(
    saved_family, tmp_path
):
    bundle, _ = saved_family
    archive = tmp_path / "plans.lm"
    bundle.save(archive)
    with patch.object(tables, "decode", wraps=tables.decode) as decode:
        for read in (read_saved_plan_config, TrainingBundle.load):
            read(archive)
            assert decode.call_args.kwargs["expanded_limit"] == 16 << 30
            read(archive, max_metadata_bytes=4 << 20)
            assert decode.call_args.kwargs["expanded_limit"] == 4 << 20


@pytest.mark.parametrize(
    "change",
    [
        "capability",
        "optimizer",
        "worker",
        "coverage",
        "layout",
        "admission",
        "duplicate",
    ],
)
def test_bundle_rejects_missing_capabilities_and_changed_saved_proofs(
    saved_family, change
):
    bundle, _ = saved_family
    metadata = plain(bundle.metadata)
    plans = {rank: dict(plans) for rank, plans in bundle.plans.items()}
    if change == "capability":
        metadata["candidates"].pop()
    elif change == "optimizer":
        name = next(
            row["workers"][0][change]
            for row in metadata["candidates"]
            if row["workers"][0][change] is not None
        )
        del plans[0][name]
    elif change == "worker":
        plans[1] = plans.pop(0)
    elif change == "coverage":
        metadata["coverage"][0]["proof"]["max_datums"] += 1
    elif change == "layout":
        metadata["candidates"][0]["layout"]["staging_bytes"] += 1
    elif change == "admission":
        metadata["memory"][0]["execution_bytes"] -= 1
    elif change == "duplicate":
        metadata["candidates"].append(metadata["candidates"][0])
    with pytest.raises(ValueError):
        replace(bundle, plans=plans, metadata=metadata).recheck(installed())


def test_bundle_accepts_missing_optional_coverage_proof(saved_family):
    bundle, _ = saved_family
    metadata = plain(bundle.metadata)
    metadata["coverage"] = []
    restored = replace(bundle, metadata=metadata).recheck(installed())
    assert restored.families and not restored.coverage


def test_worker_binding_reuses_controller_validation_of_the_exact_artifact(
    saved_family,
):
    bundle, checked = saved_family
    validated = bundle.recheck(installed())
    count = len(checked)
    assert count == sum(map(len, bundle.plans.values()))
    bound = bundle_validation.bind_bundle(bundle, validated.inventory)
    assert manifest(bound) == manifest(validated)
    assert bound.plans == validated.plans
    assert len(checked) == count
    # A new service-boundary recheck still performs strict validation. There is
    # no public skip-validation option or cache keyed only by a filename.
    bundle.recheck(installed())
    assert len(checked) == 2 * count


def test_bundle_rechecks_source_scenarios_and_rejects_unreferenced_artifacts(
    saved_family,
):
    bundle, _ = saved_family
    key = next(iter(bundle.sources))
    sources = dict(bundle.sources)
    sources[key] = replace(
        sources[key], metadata={**sources[key].metadata, "measurement_scenario": {}}
    )
    with pytest.raises(ValueError, match="policy/scenario"):
        replace(bundle, sources=sources).recheck(installed())
    sources = {**bundle.sources, "a" * 64: bundle.sources[key]}
    with pytest.raises(ValueError, match="referenced source"):
        replace(bundle, sources=sources).recheck(installed())
    plans = {0: {**bundle.plans[0], "b" * 64: next(iter(bundle.plans[0].values()))}}
    with pytest.raises(ValueError, match="referenced worker"):
        replace(bundle, plans=plans).recheck(installed())
    config = replace(
        bundle.config,
        engine_source=replace(bundle.config.engine_source, digest="c" * 64),
    )
    with pytest.raises(ValueError, match="missing a required worker Plan"):
        replace(bundle, config=config).recheck(installed())


def test_bundle_entry_checksums_duplicates_and_versions_are_strict(saved_family):
    bundle, _ = saved_family
    value = bundle.to_dict()
    value["plans"][0]["value"]["timeline"]["makespan_ns"] += 1
    with pytest.raises(ValueError, match="artifact identity"):
        TrainingBundle.from_dict(value, payloads=bundle._archive_payloads())
    value = bundle.to_dict()
    value["plans"].append(value["plans"][0])
    with pytest.raises(ValueError, match="duplicate bundle Plan"):
        TrainingBundle.from_dict(value, payloads=bundle._archive_payloads())
    value = bundle.to_dict()
    value["sources"].append(value["sources"][0])
    with pytest.raises(ValueError, match="duplicate bundle source"):
        TrainingBundle.from_dict(value, payloads=bundle._archive_payloads())
    for version in (True, 3):
        with pytest.raises(ValueError, match="unsupported training bundle"):
            TrainingBundle.from_dict({**bundle.to_dict(), "version": version})


def test_bundle_archive_tables_preserve_old_json_reading_and_checksum_checks(
    saved_family, tmp_path
):
    bundle, _ = saved_family
    path = tmp_path / "bundle.lm"
    bundle.save(path)
    with zipfile.ZipFile(path) as source:
        manifest = json.loads(source.read("manifest.json"))
        assert manifest["version"] == 2 and manifest["payload"] == "artifact.bin"
        contents = {name: source.read(name) for name in source.namelist()}
    corrupted = dict(contents)
    data = bytearray(corrupted["artifact.bin"])
    data[-1] ^= 1
    corrupted["artifact.bin"] = bytes(data)
    invalid = tmp_path / "corrupt.lm"
    with zipfile.ZipFile(invalid, "w") as output:
        for name, data in corrupted.items():
            output.writestr(name, data)
    with pytest.raises(ValueError, match="checksum"):
        TrainingBundle.load(invalid)
    # Retained numerical/performance evidence still uses the original archive.
    # Reproduce that exact data schema, without changing its source identities.
    raw = json.dumps(bundle.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    manifest.update(
        version=1, payload="artifact.json", sha256=hashlib.sha256(raw).hexdigest()
    )
    original = tmp_path / "original.lm"
    with zipfile.ZipFile(original, "w") as output:
        output.writestr("manifest.json", json.dumps(manifest))
        output.writestr("artifact.json", raw)
        for name, data in contents.items():
            if name.startswith("blobs/"):
                output.writestr(name, data)
    assert (
        TrainingBundle.load(original).to_dict() == TrainingBundle.load(path).to_dict()
    )


def test_bundle_raw_load_and_inventory_rejection_need_no_framework(
    saved_family, tmp_path
):
    bundle, _ = saved_family
    # Removing a capability must fail before any native recheck, even in a new
    # process without the test's native fixture substitutions.
    metadata = plain(bundle.metadata)
    metadata["candidates"].pop()
    path = tmp_path / "missing.lm"
    replace(bundle, metadata=metadata).save(path)
    script = """
import sys
for name in ('torch', 'triton', 'mlops', 'localmotion_workloads'):
    sys.modules[name] = None
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from engine_tests.training.test_setup_resolution import installed
bundle = TrainingBundle.load(sys.argv[1])
try:
    bundle.recheck(installed())
except ValueError as error:
    assert 'every requested' in str(error), str(error)
else:
    raise AssertionError('incomplete capability family accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_planner_validation_reused_only_for_matching_archive_and_installation(
    saved_family, tmp_path, monkeypatch
):
    from localmotion.training.preparation.artifacts import receipts

    root = tmp_path / "receipts"
    monkeypatch.setenv("LOCALMOTION_PLAN_VALIDATION_CACHE", str(root))
    bundle, checked = saved_family
    path = tmp_path / "plans.lm"
    bundle.save(path)
    monkeypatch.setattr(receipts, "load_registry", lambda packages: installed())
    receipts.validate_plans(path)
    strict_checks = len(checked)
    assert strict_checks > 0
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = TrainingBundle.load(path)
    rebound = replace(
        loaded.config,
        execution=replace(
            loaded.config.execution,
            profiler={"start_step": 1, "num_steps": 2, "gpu_metrics": False},
        ),
    )
    for config in (bundle.config, rebound):
        family = receipts.admit_saved_bundle(
            loaded.with_initialization(config),
            checksum,
            setup.resolve_plan_setup(installed(), config),
        )
        assert set(family.plans) == set(loaded.plans)
        assert len(checked) == strict_checks
    # Another archive or validator must earn its own receipt.
    other = tmp_path / "other.lm"
    loaded.with_initialization(rebound).save(other)
    receipts.validate_plans(other)
    assert len(checked) == 2 * strict_checks
    monkeypatch.setattr(receipts, "_library_checksum", lambda: "a" * 64)
    receipts.validate_plans(path)
    assert len(checked) == 3 * strict_checks
    # An explicit recheck remains a full independent verification.
    loaded.recheck(installed())
    assert len(checked) == 4 * strict_checks


def test_failed_validation_writes_no_receipt_and_read_only_cache_is_optional(
    saved_family, tmp_path, monkeypatch
):
    from localmotion.training.preparation.artifacts import receipts

    root = tmp_path / "receipts"
    monkeypatch.setenv("LOCALMOTION_PLAN_VALIDATION_CACHE", str(root))
    bundle, checked = saved_family
    path = tmp_path / "plans.lm"
    metadata = plain(bundle.metadata)
    metadata["candidates"].pop()
    replace(bundle, metadata=metadata).save(path)
    monkeypatch.setattr(receipts, "load_registry", lambda packages: installed())
    with pytest.raises(ValueError):
        receipts.validate_plans(path)
    assert not list(root.iterdir())
    # A cache path on a read-only deployment can be unavailable.
    monkeypatch.setenv("LOCALMOTION_PLAN_VALIDATION_CACHE", str(path))
    bundle.save(path)
    receipts.validate_plans(path)
    assert checked


def test_validate_plans_checks_every_named_executable(
    saved_family, tmp_path, monkeypatch
):
    from localmotion import validate_plans
    from localmotion.training.preparation.artifacts import receipts

    monkeypatch.setenv("LOCALMOTION_PLAN_VALIDATION_CACHE", str(tmp_path / "checks"))
    monkeypatch.setattr(receipts, "load_registry", lambda packages: installed())
    bundle, checked = saved_family
    members = tmp_path / "variants"
    members.mkdir()
    bundle.save(members / "0.lm")
    (members / "1.lm").write_bytes((members / "0.lm").read_bytes())
    variants = [{"name": "winner"}, {"name": "same-schedule"}]
    archive = tmp_path / "plans.lm"
    write_variants(archive, "plans", tmp_path, variants)
    validate_plans(archive)
    assert checked
    assert len(list((tmp_path / "checks").iterdir())) == 1

    metadata = plain(bundle.metadata)
    metadata["candidates"].pop()
    replace(bundle, metadata=metadata).save(members / "1.lm")
    invalid = tmp_path / "invalid.lm"
    write_variants(invalid, "plans", tmp_path, variants)
    with pytest.raises(ValueError, match="every requested"):
        validate_plans(invalid)
    assert len(list((tmp_path / "checks").iterdir())) == 1
