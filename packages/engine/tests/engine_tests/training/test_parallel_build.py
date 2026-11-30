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
