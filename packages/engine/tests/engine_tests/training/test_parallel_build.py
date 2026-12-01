"""Parallel CPU candidate building and cross-candidate optimizer capture reuse."""

from __future__ import annotations

import pytest
import torch

from localmotion.build import optimizer as optimizer_mod
from localmotion.build.optimizer import reuse_optimizer_captures
from localmotion.training.preparation.phases import operations as ops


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
        batch=BatchConfig(limits={"max_examples": 8}),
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
