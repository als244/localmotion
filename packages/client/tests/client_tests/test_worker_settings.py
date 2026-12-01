"""Tests for WorkerSettings, ResolvedWorker, and per-worker resource splitting."""

from __future__ import annotations

from dataclasses import replace

import pytest

from client_tests.test_training_config import resolved as sample_resolved
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Resources,
    ServiceClient,
    WorkerSettings,
)
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.creation import TrainingCreation
from localmotion_client.protocol.hardware import (
    HardwareDevice,
    WorkerPlacement,
)
from localmotion_client.protocol.preview import (
    PreparationEstimate,
    TrainingDescription,
    TrainingPreview,
)
from localmotion_client.protocol.setup import TrainingSetup
from localmotion_client.protocol.training import ResolvedWorker


def test_worker_settings_validation_and_codec_roundtrip() -> None:
    ws = WorkerSettings(
        resources=Resources(pool="lab", node="chicago", devices=("gpu-0",)),
        memory=Memory(24, 64),
        build_candidates=BuildCandidates(),
        input_share=3,
    )
    assert ws.input_share == 3.0
    assert decode(encode(ws)) == ws

    with pytest.raises(ValueError, match="strictly positive"):
        WorkerSettings(input_share=0)
    with pytest.raises(ValueError, match=">= 0"):
        WorkerSettings(input_share=-1)
    with pytest.raises(ValueError, match="exactly one device"):
        WorkerSettings(resources=Resources(node="chicago", devices=(0, 1)))


def test_resolved_worker_codec_roundtrip() -> None:
    rw = ResolvedWorker(memory=Memory(16, 48), input_share=1.5)
    assert decode(encode(rw)) == rw
    with pytest.raises(ValueError, match="strictly positive"):
        ResolvedWorker(memory=Memory(16, 48), input_share=0)


def test_training_setup_rejects_physical_resources_inside_workers() -> None:
    with pytest.raises(ValueError, match="cannot carry physical resources"):
        TrainingSetup(
            model=Model("regression"),
            objective=Objective("weighted_squared_error"),
            global_batch=BatchConfig(limits={"records": 8}),
            memory=Memory(4, 8),
            workers=[WorkerSettings(resources=Resources(node="chicago"))],
        )


def test_split_workers_separates_portable_and_physical_settings() -> None:
    workers = [
        WorkerSettings(
            resources=Resources(node="chicago", gpu_type="RTX 5090"),
            memory=Memory(24, 64),
            input_share=3,
        ),
        WorkerSettings(
            resources=Resources(node="tubingen", gpu_type="RTX 3090"),
            memory=Memory(16, 48),
            input_share=1,
        ),
    ]
    portable, extracted = ServiceClient._split_workers({"workers": workers})
    assert len(extracted) == 2
    assert extracted[0] == Resources(node="chicago", gpu_type="RTX 5090")
    assert extracted[1] == Resources(node="tubingen", gpu_type="RTX 3090")
    assert all(w.resources is None for w in portable["workers"])
    assert [w.input_share for w in portable["workers"]] == [3.0, 1.0]
    assert portable["memory"] == Memory(24, 64)

    with pytest.raises(ValueError, match="cannot specify both"):
        ServiceClient._split_workers(
            {"workers": workers},
            worker_resources=[Resources(node="chicago"), Resources(node="tubingen")],
        )


def test_description_and_creation_carry_worker_resources_roundtrip() -> None:
    setup = TrainingSetup(
        model=Model("regression"),
        objective=Objective("weighted_squared_error"),
        global_batch=BatchConfig(limits={"records": 8}),
        memory=Memory(4, 8),
        workers=[WorkerSettings(input_share=3), WorkerSettings(input_share=1)],
    )
    wr = (
        Resources(node="chicago", devices=("gpu-0",)),
        Resources(node="tubingen", devices=("gpu-0",)),
    )
    desc = TrainingDescription.request(setup, Resources(pool="lab"), wr)
    assert decode(encode(desc)) == desc

    with pytest.raises(ValueError, match="exactly one device"):
        TrainingDescription.request(
            setup, None, (Resources(node="chicago", devices=(0, 1)),)
        )


def test_preview_summary_displays_per_worker_budgets_and_shares() -> None:
    config = replace(
        sample_resolved(),
        workers=(
            ResolvedWorker(memory=Memory(24, 64), input_share=3.0),
            ResolvedWorker(memory=Memory(16, 48), input_share=1.0),
        ),
    )
    assert config.worker_memory(0) == Memory(24, 64)
    assert config.worker_memory(1) == Memory(16, 48)
    assert config.worker_input_share(0) == 3.0
    assert config.worker_input_share(1) == 1.0
    assert not config.has_automatic_memory()

    estimates = tuple(
        PreparationEstimate(op, 1, 1, 0)
        for op in config.operations
        if op.operation != "optim_step"
    )
    hw = (
        WorkerPlacement(
            0,
            "chicago",
            HardwareDevice("gpu-0", 0, "RTX 5090", 32 << 30, True),
        ),
        WorkerPlacement(
            1,
            "tubingen",
            HardwareDevice("gpu-0", 0, "RTX 3090", 24 << 30, True),
        ),
    )
    wr = (
        Resources(pool="lab", node="chicago", gpu_type="RTX 5090", devices=("gpu-0",)),
        Resources(pool="lab", node="tubingen", gpu_type="RTX 3090", devices=("gpu-0",)),
    )
    preview = TrainingPreview(
        config,
        estimates,
        resources=Resources(pool="lab"),
        hardware=hw,
        worker_resources=wr,
    )
    assert decode(encode(preview)) == preview
    text = preview.summary()
    assert "budget 24/64 GiB, share 3" in text
    assert "budget 16/48 GiB, share 1" in text

    creation = TrainingCreation(
        config, resources=Resources(pool="lab"), worker_resources=wr
    )
    assert decode(encode(creation)) == creation
