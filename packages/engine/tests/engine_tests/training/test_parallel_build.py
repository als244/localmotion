"""Parallel CPU candidate building and cross-candidate optimizer capture reuse."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from engine_tests.offline._example import program
from engine_tests.training.test_preparation_templates import inventory
from localmotion.build import optimizer as optimizer_mod
from localmotion.build.optimizer import reuse_optimizer_captures
from localmotion.orchestration.launch.workers import Workers
from localmotion.training.preparation.capture import build as capture
from localmotion.training.preparation.phases import operations as ops
from localmotion_client import BatchConfig, Parallelism
from localmotion_client.parallelism import InputPlacement
from localmotion_client.preparation import BuildCandidates


def test_build_parallelism_scales_with_cpus_and_respects_env(monkeypatch):
    monkeypatch.delenv("LOCALMOTION_BUILD_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(ops.os, "sched_getaffinity", lambda _: set(range(24)))
    assert ops._build_parallelism(3) == (3, 8)
    assert ops._build_parallelism(6) == (4, 6)
    assert ops._build_parallelism(1) == (1, 24)

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert ops._build_parallelism(3) == (1, 3)

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCALMOTION_BUILD_WORKERS", "1")
    assert ops._build_parallelism(3) == (1, 24)

    monkeypatch.setenv("LOCALMOTION_BUILD_WORKERS", "2")
    assert ops._build_parallelism(3) == (2, 12)


def test_serial_and_parallel_ranks_use_the_same_build_collectives(
    monkeypatch, tmp_path
):
    inv = inventory(
        global_batch=BatchConfig(limits={"max_examples": 16}),
        operations={"step": ["metrics"]},
        build_candidates=BuildCandidates(
            parallelism=[
                Parallelism.dp(num_replicas=2, inputs=InputPlacement.independent(2))
            ],
            microbatch_sizes=[1, 2, 4],
        ),
    )
    groups = ops.capture_groups(inv)
    assert len(groups) == 3
    captured = replace(program(), bindings={"unfinalized": True})
    monkeypatch.setattr(ops, "load_job", lambda root: (root, None, inv))
    monkeypatch.setattr(capture, "template_cache_key", lambda *args, **kwargs: "hit")
    monkeypatch.setattr(
        capture, "load_cached_template_program", lambda *args, **kwargs: captured
    )
    collectives = [[], []]

    def gather(worker, value):
        collectives[worker.rank].append(value)
        return [value, value]

    parallel_ranks = []

    def parallel(root, inventory, pending, group, *, max_workers, threads_per_worker):
        parallel_ranks.append((group.rank, max_workers))
        for _, _, key in pending:
            captured.save(root / "programs" / f"{key}.lm")

    monkeypatch.setattr(Workers, "gather", gather)
    monkeypatch.setattr(ops, "_run_parallel_candidates", parallel)
    for rank in range(2):
        root = tmp_path / str(rank)
        root.mkdir()
        (root / ops.JOB_NAME).touch()
        group = Workers(rank, {0: 0, 1: 1})
        monkeypatch.setattr(ops, "workers", lambda _, g=group: nullcontext(g))
        monkeypatch.setenv("LOCALMOTION_BUILD_WORKERS", str(rank + 1))
        ops.build(root)
        assert {path.stem for path in (root / "programs").glob("*.lm")} == {
            peers[rank] for peers in groups
        }
    assert parallel_ranks == [(1, 2)]
    assert collectives[0] == collectives[1]


@pytest.mark.cuda
def test_reuse_optimizer_captures_deduplicates_across_microbatch_sizes(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from localmotion import build_step

    calls: list[int] = []
    original = optimizer_mod.capture_optimizer

    def counting_capture(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(optimizer_mod, "capture_optimizer", counting_capture)

    def make_model_and_opt():
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return model, opt

    with reuse_optimizer_captures():
        m1, o1 = make_model_and_opt()
        p1 = build_step(
            m1,
            objective=lambda m, x: m(x).sum(),
            optimizer=o1,
            example_args=(torch.randn(4, 8),),
            finalize=False,
        )
        m2, o2 = make_model_and_opt()
        p2 = build_step(
            m2,
            objective=lambda m, x: m(x).sum(),
            optimizer=o2,
            example_args=(torch.randn(8, 8),),
            finalize=False,
        )
        # Different lr must miss the optimizer capture cache.
        m3 = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())
        o3 = torch.optim.AdamW(m3.parameters(), lr=5e-4)
        p3 = build_step(
            m3,
            objective=lambda m, x: m(x).sum(),
            optimizer=o3,
            example_args=(torch.randn(8, 8),),
            finalize=False,
        )

    assert len(calls) == 2
    assert p1.bindings["optimizer_bindings"] == p2.bindings["optimizer_bindings"]
    assert p3.bindings["optimizer_bindings"]


@pytest.mark.cuda
def test_persistent_template_program_cache_skips_capture_and_recovers_corruption(
    monkeypatch, tmp_path
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from localmotion.training.components import load_registry
    from localmotion.training.preparation.capture import build as capture_build
    from localmotion.training.preparation.capture.templates import capture_inventory
    from localmotion.training.preparation.configuration.layouts import prepare_layouts
    from localmotion.training.preparation.setup import resolve_training
    from localmotion_client import BatchConfig, Memory, Model, Objective, Optimizer

    monkeypatch.setenv("LOCALMOTION_BUILD_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))

    registry = load_registry(("localmotion-workloads",))
    resolved = resolve_training(
        registry,
        model=Model("regression"),
        objective=Objective("weighted_squared_error"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(limits={"max_examples": 8}),
        memory=Memory(device_gib=1, spill_gib=1),
    )
    inventory = capture_inventory(prepare_layouts(resolved))
    template_id = next(iter(inventory.templates))

    first = capture_build.build_template(
        registry, inventory, template_id, finalize=False
    )
    cached_files = list((tmp_path / "cache" / "templates").rglob("*.lm"))
    assert len(cached_files) == 1

    # Warm hit must skip build_operation (export, partitioning, Inductor) completely.
    def unexpected(*args, **kwargs):
        raise AssertionError("warm template cache hit invoked build_operation")

    monkeypatch.setattr(capture_build, "build_operation", unexpected)
    second = capture_build.build_template(
        registry, inventory, template_id, finalize=False
    )
    assert second.digest == first.digest
    assert second.bindings.get("unfinalized") is True

    # Corrupted template cache entry is ignored and overwritten on rebuild.
    monkeypatch.undo()
    monkeypatch.setenv("LOCALMOTION_BUILD_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    cached_files[0].write_bytes(b"corrupt")
    recovered = capture_build.build_template(
        registry, inventory, template_id, finalize=False
    )
    assert recovered.digest == first.digest
