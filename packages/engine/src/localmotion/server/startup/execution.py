"""Node-execution seam decoupling run creation from local vs. daemon execution.

Single-node runs execute directly through ``DirectNodeExecution`` (the existing
``NodePhases`` and ``WorkerNode`` owners, unchanged). Multi-node runs execute
uniformly through registered node daemons; one run never mixes both (D3, D13).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol

from localmotion.orchestration.capture.files import CaptureHandle
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.file_grants import LocalSource
from localmotion.orchestration.launch.host_arena import HostPartition
from localmotion.orchestration.launch.log_files import LogFiles
from localmotion.orchestration.launch.phases import (
    NodePhases,
    PhaseInvocation,
    PhaseResult,
)
from localmotion.training.worker.launch import WorkerProcess
from localmotion.training.worker.node import WorkerNode
from localmotion.training.worker.requests import NodeFiles
from localmotion.training.worker.runtime import PreparedWorker
from localmotion_client import Execution
from localmotion_client._records import Value
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.creation import TrainingCreation
from localmotion_client.protocol.hardware import WorkerPlacement
from localmotion_client.protocol.requests import ArtifactRef

if TYPE_CHECKING:
    from .configuration import LocalCreationFactory


class PhaseRunner(Protocol):
    """Sequential phase launcher owned by one preparation job."""

    @property
    def logs(self) -> Mapping[str, LogFiles]: ...

    def __call__(self, invocation: PhaseInvocation) -> PhaseResult: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


class WorkerNodeOwner(Protocol):
    """One node's live training worker group, matching `WorkerNode`."""

    @property
    def prepared(self) -> Mapping[int, PreparedWorker]: ...

    @property
    def files(self) -> NodeFiles: ...

    @property
    def logs(self) -> Mapping[int, LogFiles]: ...

    @property
    def captures(self) -> Mapping[int, CaptureHandle]: ...

    @property
    def closed(self) -> bool: ...

    def start(
        self,
        open_artifact: Callable[[ArtifactRef], AbstractContextManager[BinaryIO]],
        *,
        local_source: LocalSource | None = None,
        wait: bool = False,
        startup_timeout: float = 120,
    ) -> Mapping[int, WorkerProcess]: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class PlacementSelection:
    """Resolved physical placement shared by preview, preparation, and workers."""

    workers: tuple[WorkerPlacement, ...]
    uses_daemons: bool = False

    @property
    def devices(self) -> tuple[str, ...]:
        return tuple(worker.device.id for worker in self.workers)

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(worker.node for worker in self.workers)


def profiler_options(execution: Execution) -> dict[str, Value] | None:
    """Separate portable collector options from placement-dependent selectors."""
    if execution.profiler is None:
        return None
    return {k: v for k, v in execution.profiler.items() if k not in ("nodes", "ranks")}


class NodeExecution(Protocol):
    """Execution backend for one run's preparation phases and training workers."""

    @property
    def placement(self) -> PlacementSelection: ...

    @property
    def local_worker_host_arena(self) -> bool:
        """Whether workers' host memory is admitted on the service host."""
        ...

    def plan_host_limit(
        self, creation: TrainingCreation, capture: ProfilerSettings | None
    ) -> int | None: ...

    def open_phases(
        self,
        *,
        creation: TrainingCreation,
        root: Path,
        transfers: BufferBudget,
        phase_host: HostPartition | None,
        admitted: Callable[[str], None],
    ) -> PhaseRunner: ...

    def build_worker_nodes(
        self,
        *,
        creation: TrainingCreation,
        workers: Mapping[int, PreparedWorker],
        weights: Sequence[ArtifactRef],
        root: Path,
        transfers: BufferBudget,
        worker_host: HostPartition | None,
        capture: ProfilerSettings | None,
    ) -> tuple[WorkerNodeOwner, ...]: ...


class DirectNodeExecution:
    """Existing single-node direct backend using local `NodePhases` and `WorkerNode`."""

    def __init__(
        self, factory: LocalCreationFactory, placement: PlacementSelection
    ) -> None:
        if placement.uses_daemons:
            raise ValueError(
                "DirectNodeExecution cannot drive daemon-backed placements"
            )
        self._factory = factory
        self._placement = placement

    @property
    def placement(self) -> PlacementSelection:
        return self._placement

    @property
    def local_worker_host_arena(self) -> bool:
        return True

    def plan_host_limit(
        self, creation: TrainingCreation, capture: ProfilerSettings | None
    ) -> int | None:
        from .creation import reserved_host_bytes

        factory, limits = self._factory, self._factory.limits
        ranks = len(self._placement.devices)
        fixed = reserved_host_bytes(
            limits,
            factory.base_host_bytes,
            creation.config.execution.max_staging_bytes,
            ranks,
        ) + (
            0
            if capture is None
            else len(capture.selected(range(ranks))) * limits.profiler.host_bytes
        )
        return max(0, factory.node.capacity.host_bytes - fixed)

    def open_phases(
        self,
        *,
        creation: TrainingCreation,
        root: Path,
        transfers: BufferBudget,
        phase_host: HostPartition | None,
        admitted: Callable[[str], None],
    ) -> PhaseRunner:
        factory, limits = self._factory, self._factory.limits
        return NodePhases(
            factory.node,
            devices=self._placement.devices,
            host_bytes=limits.preparation_host_bytes,
            root=root,
            disk=factory.disk,
            memory=transfers,
            log_limit_bytes=limits.log_bytes,
            wait_for_resources=creation.wait_for_resources,
            admitted=admitted,
            host=phase_host,
        )

    def build_worker_nodes(
        self,
        *,
        creation: TrainingCreation,
        workers: Mapping[int, PreparedWorker],
        weights: Sequence[ArtifactRef],
        root: Path,
        transfers: BufferBudget,
        worker_host: HostPartition | None,
        capture: ProfilerSettings | None,
    ) -> tuple[WorkerNodeOwner, ...]:
        factory, limits = self._factory, self._factory.limits
        node = WorkerNode(
            factory.node,
            workers,
            dict(zip(workers, self._placement.devices, strict=True)),
            dict.fromkeys(workers, limits.worker),
            packages=factory.packages,
            weights=weights,
            root=root,
            cache=factory.cache,
            disk=factory.disk,
            memory=transfers,
            # Direct single-node runs use a private run-owned file rendezvous.
            environment={
                **factory.environment,
                "LOCALMOTION_RENDEZVOUS": (root / "rendezvous").as_uri(),
            },
            log_limit_bytes=limits.log_bytes,
            host_memory=worker_host,
            capture_limits=None if capture is None else limits.profiler,
        )
        return (node,)
