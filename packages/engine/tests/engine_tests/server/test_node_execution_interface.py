"""Phase 2 tests: NodeExecution seam, DirectNodeExecution, and D13 no-mixing rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from localmotion.orchestration.launch.admission import (
    AssignedDevice,
    NodeAdmission,
    NodeCapacity,
)
from localmotion.orchestration.nodes.authentication import NodeAccess
from localmotion.orchestration.nodes.protocol import Join
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.server.startup.configuration import (
    LocalCreationFactory,
    LocalCreationLimits,
)
from localmotion.server.startup.execution import (
    DirectNodeExecution,
    PlacementSelection,
)
from localmotion.server.storage import ServiceStorage
from localmotion.training.components import load_registry
from localmotion.training.preparation.setup import resolve_training
from localmotion.training.worker.resources import WorkerHost
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Optimizer,
    Resources,
    Weights,
    WorkerSettings,
)
from localmotion_client.buffers import BufferBudget
from localmotion_client.parallelism import data_parallel
from localmotion_client.protocol.hardware import HardwareDevice, HardwareNode
from localmotion_client.protocol.preview import TrainingDescription
from localmotion_client.protocol.setup import TrainingSetup, training_request


def _make_factory(
    tmp_path: Path,
    *,
    local_devices: tuple[AssignedDevice, ...],
    remote_nodes: tuple[HardwareNode, ...] = (),
    with_daemon_backend: bool = False,
) -> tuple[
    LocalCreationFactory, NodeAdmission, ServiceStorage, list[PlacementSelection]
]:
    capacity = NodeCapacity(
        node_id="local-node",
        devices=local_devices,
        host_bytes=128 << 30,
        cpu_count=8,
        driver="570.0",
    )
    admission = NodeAdmission(capacity)
    storage_mem = BufferBudget(64 << 20, 128)
    storage = ServiceStorage(
        tmp_path / "service",
        cache_root=tmp_path / "cache",
        incarnation="inc-test",
        memory=storage_mem,
        request_host_bytes=8 << 20,
        max_request_owners=8,
        max_artifact_owners=8,
        artifact_bytes=64 << 20,
        artifact_count=64,
    )
    storage.recover()
    registry = NodeRegistry("inc-test", max_nodes=8)
    for node in remote_nodes:
        access = NodeAccess(node.id, node.pool)
        registry.join(
            access,
            Join(
                incarnation=f"inc-{node.id}",
                hardware=node,
                packages=("localmotion-workloads",),
                worker_address="192.168.50.32",
            ),
        )
    captured: list[PlacementSelection] = []

    def _daemon_backend(
        factory: LocalCreationFactory, placement: PlacementSelection
    ) -> DirectNodeExecution:
        captured.append(placement)
        return DirectNodeExecution(
            factory, PlacementSelection(placement.workers, uses_daemons=False)
        )

    limits = LocalCreationLimits(
        preparation_host_bytes=4 << 30,
        preparation_disk_bytes=4 << 30,
        worker=WorkerHost(512 << 20, 512 << 20),
        transfer_bytes=64 << 20,
        publication_bytes=64 << 20,
        log_bytes=4 << 20,
        max_preparation_files=1024,
    )
    factory = LocalCreationFactory(
        storage,
        admission,
        packages=("localmotion-workloads",),
        root=tmp_path / "runs",
        cache=tmp_path / "cache",
        environment={},
        limits=limits,
        disk=BufferBudget(16 << 30, 4096),
        base_host_bytes=1 << 30,
        pool="lab",
        nodes=registry,
        daemon_execution=_daemon_backend if with_daemon_backend else None,
    )
    return factory, admission, storage, captured


def _dp2_setup() -> TrainingSetup:
    workload = TrainingSetup(
        model=Model(
            "llama3", config={"preset": "tiny"}, initialize=Weights.random(seed=0)
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 4096,
                "max_sequence_length": 1024,
                "max_sequences": 16,
            }
        ),
        memory=Memory(16, 32),
        workers=[
            WorkerSettings(memory=Memory(24, 48), input_share=3),
            WorkerSettings(memory=Memory(16, 32), input_share=1),
        ],
    )
    return training_request(
        workload, {"build_candidates": BuildCandidates(parallelism=[data_parallel(2)])}
    )


def test_direct_execution_selected_for_local_node(tmp_path: Path) -> None:
    factory, admission, storage, _ = _make_factory(
        tmp_path,
        local_devices=(
            AssignedDevice("gpu-0", "0", 32 << 30, "RTX 5090"),
            AssignedDevice("gpu-1", "1", 32 << 30, "RTX 5090"),
        ),
    )
    try:
        setup = resolve_training(
            load_registry(("localmotion-workloads",)), _dp2_setup()
        )
        execution = factory.execution_for(setup)
        assert isinstance(execution, DirectNodeExecution)
        assert not execution.placement.uses_daemons
        assert execution.local_worker_host_arena
        assert execution.placement.devices == ("gpu-0", "gpu-1")
    finally:
        storage.close()
        admission.close()


def test_daemon_execution_enforces_no_mixing_and_selects_remote_nodes(
    tmp_path: Path,
) -> None:
    chicago_remote = HardwareNode(
        "chicago",
        "lab",
        (HardwareDevice("c-0", 0, "RTX 5090", 32 << 30, True),),
        128 << 30,
        128 << 30,
        driver="570.0",
    )
    tubingen_remote = HardwareNode(
        "tubingen",
        "lab",
        (HardwareDevice("t-0", 0, "RTX 3090", 24 << 30, True),),
        128 << 30,
        128 << 30,
        driver="570.0",
    )
    factory, admission, storage, captured = _make_factory(
        tmp_path,
        local_devices=(AssignedDevice("local-0", "0", 32 << 30, "RTX 5090"),),
        remote_nodes=(chicago_remote, tubingen_remote),
        with_daemon_backend=True,
    )
    try:
        setup_rec = _dp2_setup()
        # D13: mixing local direct GPU and a remote node daemon is refused.
        with pytest.raises(ValueError, match="cannot mix direct local GPUs"):
            factory.describe(
                TrainingDescription.request(
                    setup_rec,
                    Resources(pool="lab"),
                    (Resources(node="local-node"), Resources(node="tubingen")),
                )
            )
        # All-daemon placement across chicago + tubingen succeeds end-to-end.
        preview = factory.describe(
            TrainingDescription.request(
                setup_rec,
                Resources(pool="lab"),
                (Resources(node="chicago"), Resources(node="tubingen")),
            )
        )
        assert [(w.node, w.device.gpu_type) for w in preview.hardware] == [
            ("chicago", "RTX 5090"),
            ("tubingen", "RTX 3090"),
        ]
        resolved = resolve_training(
            load_registry(("localmotion-workloads",)), config=preview.config
        )
        factory.execution_for(
            resolved,
            resources=preview.resources,
            worker_resources=preview.worker_resources,
        )
        assert len(captured) == 1
        assert captured[0].uses_daemons
        assert captured[0].nodes == ("chicago", "tubingen")
    finally:
        storage.close()
        admission.close()
