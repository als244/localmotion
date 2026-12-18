"""A one-device producer and a separate full-world measurement job."""

from dataclasses import replace
from zipfile import ZipFile

import pytest

from engine_tests.fixtures.component_operations import components
from engine_tests.offline._example import program
from engine_tests.training.test_allocation_coverage import certify, compiler_fixture
from engine_tests.training.test_preparation_templates import (
    inventory as fixture_inventory,
)
from engine_tests.training.test_setup_resolution import arguments, installed
from localmotion import Program, prebuild_training
from localmotion.artifacts.collection import BUILD_FORMAT, PhaseCollection
from localmotion.server import BearerTokens, Server
from localmotion.server.startup.daemon_execution import _phase_inputs
from localmotion.training.inputs.adapters import InputAdapter
from localmotion.training.preparation import prebuilt, setup
from localmotion.training.preparation.capture import build as capture
from localmotion.training.preparation.capture.allocation_coverage import (
    validate_allocation_coverage,
)
from localmotion.training.preparation.capture.target import check_target
from localmotion.training.preparation.capture.templates import validate_template
from localmotion.training.preparation.phases import artifacts, job
from localmotion_client import (
    BatchConfig,
    Memory,
    Parallelism,
    TrainingSetup,
)
from localmotion_client.parallelism import InputPlacement
from localmotion_client.preparation import BuildCandidates
from localmotion_client.protocol.inputs import TensorField


def test_only_an_unfinalized_capture_can_move_between_compatible_gpu_models(
    monkeypatch,
):
    from localmotion.pytorch import toolchain

    target = {
        "gpu": "H100 SXM",
        "capability": [9, 0],
        "torch_build": "compiler",
        "cuda": "13.2",
        "blas_workspace_bytes": 32,
    }
    monkeypatch.setattr(toolchain, "build_setup", lambda _: target)
    captured = replace(
        program(),
        setup={**target, "gpu": "H100 PCIe"},
        bindings={"unfinalized": True, "compiled_device_index": 0},
    )
    rebound = check_target(captured, for_finalization=True)
    assert rebound.setup["gpu"] == "H100 SXM" and captured.setup["gpu"] == "H100 PCIe"
    assert check_target(rebound) is rebound
    with pytest.raises(ValueError, match="measurement device/toolchain"):
        check_target(captured)
    finalized = replace(captured, bindings={"compiled_device_index": 0})
    with pytest.raises(ValueError, match="measurement device/toolchain"):
        check_target(finalized, for_finalization=True)
    for difference in (
        {"capability": [8, 0]},
        {"torch_build": "other"},
        {"cuda": "12.9"},
        {"blas_workspace_bytes": 64},
    ):
        with pytest.raises(ValueError, match="measurement device/toolchain"):
            check_target(
                replace(captured, setup={**captured.setup, **difference}),
                for_finalization=True,
            )


def test_private_target_copy_preserves_allocation_coverage(tmp_path, monkeypatch):
    from localmotion.pytorch import toolchain

    inventory = fixture_inventory()
    template = next(iter(inventory.templates.values()))
    setup = {"gpu": "H100 PCIe", "capability": [9, 0]}
    raw = compiler_fixture(template)
    captured = certify(
        template,
        replace(
            raw,
            setup=setup,
            bindings={
                **raw.bindings,
                "unfinalized": True,
                "compiled_device_index": 0,
            },
        ),
    )
    path = tmp_path / "programs" / f"{template.id}.lm"
    captured.save(path)
    monkeypatch.setattr(
        toolchain, "build_setup", lambda _: {**setup, "gpu": "H100 SXM"}
    )
    target = artifacts.program_at(tmp_path, inventory, template.id)
    validate_allocation_coverage(template, target)
    assert target.setup["gpu"] == "H100 SXM"
    assert Program.load(path).digest == captured.digest
    # Rebinding must still reject an invalid proof from the producer.
    replace(captured, setup={**setup, "gpu": "changed after capture"}).save(path)
    with pytest.raises(ValueError, match="allocation coverage"):
        artifacts.program_at(tmp_path, inventory, template.id)


def dp_settings():
    return arguments() | dict(
        global_batch=BatchConfig(limits={"max_examples": 16}),
        operations={"step": ["metrics"]},
        build_candidates=BuildCandidates(
            parallelism=[
                Parallelism.dp(num_replicas=8, inputs=InputPlacement.independent(8))
            ],
            microbatch_sizes=[1],
        ),
    )


def fake_compiler(monkeypatch, registry, settings):
    monkeypatch.setattr(prebuilt, "load_registry", lambda _: registry)
    monkeypatch.setattr(job, "load_registry", lambda _: registry)
    inventory = prebuilt.capture_inventory(
        prebuilt.prepare_layouts(prebuilt.resolve_training(registry, **settings))
    )
    templates = {t.binding.logical_rank: t for t in inventory.templates.values()}
    ranks = []
    mapping = {rank: rank for rank in range(8)}

    def capture_rank(model, binding, example, *, options, optimizer):
        rank = binding.logical_rank
        assert (options["target"], options["rank_map"], options["finalize"]) == (
            "cuda:0",
            mapping,
            False,
        )
        ranks.append(rank)
        raw = compiler_fixture(templates[rank])
        return replace(
            raw,
            bindings={
                **raw.bindings,
                "unfinalized": True,
                "training_operation": {**binding.signature(), "optimizer": "fixture"},
            },
        )

    monkeypatch.setattr(capture, "build_operation", capture_rank)
    monkeypatch.setattr(capture, "template_cache_key", lambda *a, **kw: None)
    monkeypatch.setattr(capture, "load_cached_template_program", lambda *a, **kw: None)
    return templates, ranks


def test_one_gpu_build_then_independent_eight_rank_measurement(tmp_path, monkeypatch):
    settings = dp_settings()
    templates, ranks = fake_compiler(monkeypatch, installed(), settings)
    source = prebuild_training(tmp_path / "build", packages=(), **settings)
    assert ranks == [0]
    for rank, template in templates.items():
        built = Program.load(source / "programs" / f"{template.id}.lm")
        validate_template(template, built)
        validate_allocation_coverage(template, built)
        assert built.bindings["training_operation"]["logical_rank"] == rank
        assert built.bindings["training_operation"]["buffer"] == rank
        assert built.bindings["training_operation"]["optimizer"] == "fixture"
    saved = job.PreparationJob.load(source / job.PREBUILT_NAME)
    target = tmp_path / "measure"
    limits = {"max_disk_bytes": 16 << 20, "max_files": 64}
    incompatible = replace(saved, config=replace(saved.config, memory=Memory(1, 1)))
    with pytest.raises(ValueError, match="different packages or settings"):
        prebuilt.stage_prebuilt(source, target, incompatible, **limits)
    with pytest.raises(ValueError, match="disk envelope"):
        prebuilt.stage_prebuilt(source, target, saved, max_disk_bytes=1, max_files=64)
    files = sorted((source / "programs").glob("*.lm"))
    missing = files[-1].with_suffix(".moved")
    files[-1].rename(missing)
    with pytest.raises(ValueError, match="missing a regular file"):
        prebuilt.stage_prebuilt(source, target, saved, **limits)
    assert not target.exists()
    missing.rename(files[-1])

    prebuilt.stage_prebuilt(source, target, saved, **limits)
    launches = []
    monkeypatch.setattr(job, "run_phases", lambda *a, **kw: launches.append(kw))
    job.measure_job(target, packages=(), config=saved.config)
    assert len(launches) == 1
    assert launches[0]["ranks"] == launches[0]["preparation_ranks"] == 8
    assert launches[0]["phases"] == ("measure", "communicate")
    # Finalization on the consumer changes only its private copy.
    source_bytes = files[0].read_bytes()
    staged = target / "programs" / files[0].name
    assert staged.read_bytes() == source_bytes
    staged.write_bytes(b"finalized on target")
    assert files[0].read_bytes() == source_bytes


def test_remote_workers_retain_prebuilt_provenance(tmp_path, monkeypatch):
    settings = dp_settings()
    templates, _ = fake_compiler(monkeypatch, installed(), settings)
    source = prebuild_training(tmp_path / "build", packages=(), **settings)
    saved = job.PreparationJob.load(source / job.PREBUILT_NAME)
    controller = tmp_path / "controller"
    prebuilt.stage_prebuilt(
        source, controller, saved, max_disk_bytes=16 << 20, max_files=64
    )

    # The worker has a compatible, newer installation than the Build producer.
    engine, client = setup.setup_sources()
    current = replace(engine, digest="0" * 64)
    monkeypatch.setattr(setup, "setup_sources", lambda: (current, client))
    for phase in ("measure", "communicate"):
        worker = tmp_path / phase
        for name, path in _phase_inputs(phase, controller, 1, {templates[1].id}):
            dest = worker / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(path.read_bytes())
        job.load_job(worker)
        assert job.PreparationJob.load(worker / job.PREBUILT_NAME) == saved
        (worker / job.PREBUILT_NAME).unlink()
        with pytest.raises(ValueError, match="source identity changed"):
            job.load_job(worker)


def test_portable_build_file_stages_every_rank_for_measurement(tmp_path, monkeypatch):
    settings = dp_settings()
    templates, ranks = fake_compiler(monkeypatch, installed(), settings)
    monkeypatch.chdir(tmp_path)
    build_candidates = settings.pop("build_candidates")
    source = prebuild_training(
        settings=TrainingSetup(**settings),
        build_candidates=build_candidates,
        packages=(),
    )
    settings["build_candidates"] = build_candidates
    assert source == tmp_path / "builds.lm"
    assert source.is_file() and ranks == [0]
    with pytest.raises(FileExistsError):
        prebuild_training(source, packages=(), **settings)
    service = Server(
        service_root=tmp_path / "service",
        prebuilt=source,
        authentication=BearerTokens({"t" * 32: "trainer"}),
    )
    assert service.prebuilt_directory == source
    limits = {"max_disk_bytes": 16 << 20, "max_files": 64}
    target = tmp_path / "measure"
    with ZipFile(source) as archive:
        members = {f"programs/{t.id}.lm" for t in templates.values()}
        logical = PhaseCollection(archive, kind=BUILD_FORMAT, max_files=64)
        assert logical.files.keys() == members | {job.PREBUILT_NAME}
        with logical.open(job.PREBUILT_NAME) as stream:
            saved = job.PreparationJob.load(stream)
        with pytest.raises(ValueError, match="disk envelope"):
            prebuilt.stage_prebuilt(
                source, target, saved, **(limits | {"max_disk_bytes": 1})
            )
        with pytest.raises(ValueError, match="file-count envelope"):
            prebuilt.stage_prebuilt(
                source, target, saved, **(limits | {"max_files": 5})
            )
        assert not target.exists()
        prebuilt.stage_prebuilt(source, target, saved, **limits)
        legacy = tmp_path / "older-builds.lm"
        with ZipFile(legacy, "x") as flat:
            for member in logical.files:
                with logical.open(member) as content:
                    data = content.read()
                assert (target / member).read_bytes() == data
                flat.writestr(member, data)
    prebuilt.stage_prebuilt(legacy, tmp_path / "legacy-stage", saved, **limits)
    launches = []
    monkeypatch.setattr(job, "run_phases", lambda *a, **kw: launches.append(kw))
    job.measure_job(target, packages=(), config=saved.config)
    assert launches[0]["phases"] == ("measure", "communicate")
    assert launches[0]["preparation_ranks"] == 8

    with ZipFile(source, "a") as archive:
        archive.writestr("unrelated", b"")
    fresh = tmp_path / "retry"
    with pytest.raises(ValueError, match="archive members"):
        prebuilt.stage_prebuilt(source, fresh, saved, **limits)
    assert not fresh.exists()


def test_equal_shapes_with_rank_dependent_adapter_values_get_separate_captures(
    tmp_path,
    monkeypatch,
):
    path = ("inputs", "group")

    def adapter(config, layout):
        def fill(context, arrays):
            arrays[path].fill(context.layout.logical_rank % 2)

        return InputAdapter(
            metadata=[TensorField(path, "int32", (1,))], fill=fill, padding_safe=True
        )

    registry = installed(
        model=replace(components()[0].component, input_adapter=adapter)
    )
    settings = dp_settings()
    _, ranks = fake_compiler(monkeypatch, registry, settings)
    prebuild_training(tmp_path / "build", packages=(), **settings)
    assert ranks == [0, 1]
