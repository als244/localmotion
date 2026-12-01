"""A one-device producer and a separate full-world profiling job."""

from dataclasses import replace

import pytest

from engine_tests.offline._example import program
from engine_tests.training.test_setup_resolution import arguments, installed
from localmotion import prebuild_training
from localmotion.training.preparation import prebuilt
from localmotion.training.preparation.capture import build as capture
from localmotion.training.preparation.capture.target import check_target
from localmotion.training.preparation.phases import job
from localmotion_client import BatchConfig, Memory, Parallelism, Preparation
from localmotion_client.parallelism import InputPlacement
from localmotion_client.preparation import BuildCandidates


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


def test_one_gpu_build_then_independent_eight_rank_measurement(tmp_path, monkeypatch):
    settings = arguments() | dict(
        parallelism=Parallelism.dp(
            num_replicas=8, inputs=InputPlacement.independent(8)
        ),
        batch=BatchConfig(limits={"max_examples": 16}),
        operations={"step": ["metrics"]},
        prepare=Preparation(candidates=BuildCandidates(microbatch_sizes=[1])),
    )
    monkeypatch.setattr(prebuilt, "load_registry", lambda _: installed())
    monkeypatch.setattr(job, "load_registry", lambda _: installed())
    ranks = []
    mapping = {rank: rank for rank in range(8)}

    def capture_rank(registry, inventory, key, *, target, rank_map, finalize):
        rank = inventory.templates[key].binding.logical_rank
        assert (target, rank_map, finalize) == ("cuda:0", mapping, False)
        ranks.append(rank)
        return replace(program(), bindings={"unfinalized": True, "rank": rank})

    monkeypatch.setattr(capture, "build_template", capture_rank)
    source = prebuild_training(tmp_path / "build", packages=(), **settings)
    assert sorted(ranks) == list(range(8))
    saved = job.PreparationJob.load(source / job.PREBUILT_NAME)
    target = tmp_path / "profile"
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
    assert launches[0]["phases"] == ("profile", "communicate")
    # Finalization on the consumer changes only its private copy.
    source_bytes = files[0].read_bytes()
    staged = target / "programs" / files[0].name
    assert staged.read_bytes() == source_bytes
    staged.write_bytes(b"finalized on target")
    assert files[0].read_bytes() == source_bytes
