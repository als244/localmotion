"""Deployment configuration for local training creation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from localmotion.checkpoint.file_digest import checksum_cache
from localmotion.orchestration.capture.files import CollectorLimits
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.admission import (
    NodeAdmission,
)
from localmotion.orchestration.nodes.hardware import node_hardware
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.orchestration.nodes.selection import (
    HardwareSelectionError,
    Selection,
    select_hardware,
)
from localmotion.server.artifacts import ArtifactStore
from localmotion.server.startup.execution import (
    DirectNodeExecution,
    NodeExecution,
    PlacementSelection,
)
from localmotion.server.startup.memory import (
    resolve_worker_memories,
    worker_device_request_bytes,
)
from localmotion.server.startup.model_sources import local_model_source
from localmotion.server.storage import ServiceStorage
from localmotion.training.components import load_registry
from localmotion.training.preparation.setup import (
    ResolvedSetup,
    resolve_plan_setup,
    resolve_training,
)
from localmotion.training.worker.resources import WorkerHost
from localmotion_client import Execution, Model, Parallelism, Resources
from localmotion_client._records import integer, names, number, text
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.creation import PlanSelection
from localmotion_client.protocol.hardware import HardwareInventory, WorkerPlacement
from localmotion_client.protocol.preview import TrainingDescription, TrainingPreview
from localmotion_client.protocol.runs import RunInfo
from localmotion_client.protocol.training import Origin

if TYPE_CHECKING:
    from .creation import LocalCreation


@dataclass(frozen=True)
class LocalCreationLimits:
    """Envelopes of one run's creation and workers, as `ServerLimits.creation`.

    A deployment qualifies them for the components it installs; none is
    estimated from pool sizes or idle memory use. A preparation that exceeds
    an envelope fails with the envelope named, and its directory is removed
    unpublished. Compiler caches shared outside the service are the
    deployment's own.

    Parameters
    ----------
    preparation_host_bytes : int
        Host memory, in bytes, of one preparation phase process, or of a
        process that converts saved state to new Plans.
    preparation_disk_bytes : int
        Disk space, in bytes, of one creation's working directory, its caches
        included; it also bounds the Plan bundle and exported measurements.
    worker : WorkerHost
        Host allowance of each training worker.
    transfer_bytes : int
        Host memory, in bytes, for streaming files between the service and
        its phase and worker processes.
    publication_bytes : int
        Host memory, in bytes, for publishing a live run's results, logs and
        manifests as artifacts.
    log_bytes : int
        Bytes kept of each output stream of each phase or worker process;
        the rest is dropped.
    max_preparation_files : int
        Entries a preparation's working directory may hold, measurement cache
        included. Workers whose programs differ keep one cache entry per
        worker and task.
    profiler : CollectorLimits, default CollectorLimits()
        Envelope of the execution profiler, for runs that capture.
    worker_startup_seconds : float, default 1800
        How long a started worker may take to report ready, in seconds. A
        worker binds its Plans and loads the run's model values in that
        time; one that exits is reported at once, so this bounds only one
        that hangs.

    Raises
    ------
    ValueError
        If an integer envelope is not an int of at least 1, or
        ``worker_startup_seconds`` is not a positive number.
    TypeError
        If ``worker`` is not a `WorkerHost` or ``profiler`` is not a
        `CollectorLimits`.
    """

    preparation_host_bytes: int
    preparation_disk_bytes: int
    worker: WorkerHost
    transfer_bytes: int
    publication_bytes: int
    log_bytes: int
    max_preparation_files: int
    profiler: CollectorLimits = field(default_factory=CollectorLimits)
    # A started worker binds its Plans and loads the run's model values before
    # it reports ready, so the wait grows with the checkpoint and its storage.
    # A worker that exits is seen at once; this bounds only one that hangs.
    worker_startup_seconds: float = 1800

    def __post_init__(self) -> None:
        for name in (
            "preparation_host_bytes",
            "preparation_disk_bytes",
            "transfer_bytes",
            "publication_bytes",
            "log_bytes",
            "max_preparation_files",
        ):
            integer(getattr(self, name), name, minimum=1)
        if not isinstance(self.worker, WorkerHost):
            raise TypeError("worker host envelope requires WorkerHost")
        if not isinstance(self.profiler, CollectorLimits):
            raise TypeError("profiler deployment envelope requires CollectorLimits")
        if not number(self.worker_startup_seconds, "worker startup wait", minimum=0):
            raise ValueError("worker startup wait must be positive")


class LocalCreationFactory:
    """Configuration comes from deployment; per-run choices come from storage.

    This adapter serves one assigned node. It neither discovers remote capacity
    nor requests a scheduler allocation. The node daemons of a run that spans
    nodes use the same lower level phase/worker interfaces and require their
    own allocation integration.
    """

    def __init__(
        self,
        storage: ServiceStorage,
        node: NodeAdmission,
        *,
        packages: Sequence[str],
        root: Path,
        cache: Path,
        environment: Mapping[str, str],
        limits: LocalCreationLimits,
        disk: BufferBudget,
        base_host_bytes: int,
        model_root: Path | None = None,
        prebuilt_directory: Path | None = None,
        pool: str = "default",
        nodes: NodeRegistry | None = None,
        daemon_execution: (
            Callable[[LocalCreationFactory, PlacementSelection], NodeExecution] | None
        ) = None,
    ) -> None:
        self.storage, self.node = storage, node
        self.pool = text(pool, "compute pool")
        self.nodes = nodes
        self._daemon_execution = daemon_execution
        self.packages = names(packages, "component packages")
        self.root, self.cache = root, cache
        self.model_root = model_root
        self.prebuilt_directory = prebuilt_directory
        self.environment = MappingProxyType(dict(environment))
        self.limits, self.disk = limits, disk
        # Permanent service arenas (including all registry job slots) cannot be
        # waited out. Include them when rejecting impossible combined demands.
        self.base_host_bytes = integer(base_host_bytes, "fixed service arena bytes")
        if base_host_bytes > node.capacity.host_bytes:
            raise ValueError("fixed service arenas exceed node capacity")

    def __call__(self, info: RunInfo) -> LocalCreation:
        from .creation import LocalCreation

        return LocalCreation(self, info)

    def inventory(self) -> HardwareInventory:
        local = node_hardware(self.node, pool=self.pool)
        if self.nodes is None:
            return HardwareInventory((local,))
        remote = self.nodes.inventory().nodes
        if any(node.id == local.id for node in remote) and local.devices:
            raise ValueError(
                "local allocation and remote node daemon have the same node ID"
            )
        return HardwareInventory((local, *remote) if local.devices else remote)

    def _reserved_host(
        self, setup: ResolvedSetup, workers: Sequence[WorkerPlacement]
    ) -> dict[str, int]:
        """Host memory the run holds on each node beside its spill pools."""
        from .creation import reserved_host_bytes

        ranks: dict[str, int] = {}
        for worker in workers:
            ranks[worker.node] = ranks.get(worker.node, 0) + 1
        return {
            node: reserved_host_bytes(
                self.limits,
                self.base_host_bytes,
                setup.config.execution.max_staging_bytes,
                count,
            )
            for node, count in ranks.items()
        }

    def startable(self) -> HardwareInventory:
        """The hardware a run can start on.

        When a daemon execution backend is configured alongside registered node
        daemons, startable hardware includes those registered nodes. Otherwise
        only this service's own node is selectable, so preview and creation
        always agree.
        """
        if self._daemon_execution is not None and self.nodes is not None:
            return self.inventory()
        return HardwareInventory((node_hardware(self.node, pool=self.pool),))

    def _select(
        self,
        setup: ResolvedSetup,
        *,
        resources: Resources | None = None,
        worker_resources: Sequence[Resources | None] = (),
        wait: bool = False,
        topology: Mapping[str, Sequence[int]] | None = None,
    ) -> tuple[HardwareInventory, Selection, PlacementSelection]:
        ranks = setup.context.parallelism.world_size
        return self._place(
            setup.config.parallelism,
            worker_device_request_bytes(setup.config, ranks),
            resources,
            worker_resources,
            wait,
            topology=topology,
        )

    def _place(
        self,
        layout: Parallelism,
        device_bytes: Sequence[int],
        resources: Resources | None,
        worker_resources: Sequence[Resources | None],
        wait: bool,
        *,
        topology: Mapping[str, Sequence[int]] | None = None,
    ) -> tuple[HardwareInventory, Selection, PlacementSelection]:
        inventory = self.startable()
        selection = select_hardware(
            inventory,
            ranks=layout.world_size,
            device_bytes=device_bytes,
            resources=resources,
            worker_resources=worker_resources or None,
            layout=layout,
            topology=topology,
            wait=wait,
        )
        remote_ids = (
            set()
            if self.nodes is None
            else {node.id for node in self.nodes.inventory().nodes}
        )
        selected_nodes = {worker.node for worker in selection.workers}
        # D13: a run never mixes direct local execution and node daemons.
        # If any worker lands on a registered node daemon, every node in that
        # run must be driven through a registered node daemon.
        uses_daemons = bool(selected_nodes & remote_ids)
        if uses_daemons and not selected_nodes <= remote_ids:
            raise HardwareSelectionError(
                "multi-node runs cannot mix direct local GPUs with registered "
                "node daemons; register a node daemon on every participating node"
            )
        return inventory, selection, PlacementSelection(selection.workers, uses_daemons)

    def check_plan_placement(
        self,
        row: Mapping[str, Any],
        request: PlanSelection,
        artifacts: ArtifactStore,
        model_from_bundle: Callable[[], Model],
    ) -> None:
        """Check GPU placement and each selected node's worker memory."""
        from localmotion.training.inputs.staging import StagingLimitError

        from .creation import reserved_host_bytes
        from .initialization import plan_initialization_staging

        layout = Parallelism.from_dict(row["settings"]["parallelism"])
        workers = sorted(row["worker_memory"], key=lambda r: r["rank"])
        if [r["rank"] for r in workers] != list(range(layout.world_size)):
            raise ValueError("saved plan memory must describe each logical rank")
        inventory, _, placement = self._place(
            layout,
            tuple(
                integer(r["device_budget_bytes"], "device bytes", minimum=1)
                for r in workers
            ),
            request.resources,
            request.worker_resources,
            request.wait_for_resources,
            topology=row["settings"].get("topology"),
        )
        execution = request.execution or Execution.from_dict(row["execution"])
        capture = ProfilerSettings.from_settings(execution.profiler)
        if capture is not None:
            try:
                capture.validate_world(layout.world_size)
            except ValueError as error:
                raise HardwareSelectionError(str(error)) from error
        nodes = {node.id: node for node in inventory.nodes}
        headroom = {}
        for node_id in set(placement.nodes):
            node = nodes[node_id]
            ranks = tuple(w.rank for w in placement.workers if w.node == node_id)
            count = len(ranks)
            fixed = (
                count * self.limits.worker.fixed_bytes()
                if placement.uses_daemons
                else (
                    reserved_host_bytes(
                        self.limits, 0, execution.max_staging_bytes, count
                    )
                )
            )
            if capture is not None:
                fixed += len(capture.selected(ranks)) * self.limits.profiler.host_bytes
            capacity = node.host_capacity_bytes
            if not placement.uses_daemons:
                capacity -= self.base_host_bytes
            if not request.wait_for_resources:
                capacity = min(capacity, node.host_available_bytes)
            remaining = (
                capacity
                - fixed
                - sum(
                    integer(workers[rank]["host_bytes"], "worker host bytes")
                    for rank in ranks
                )
            )
            if remaining < 0:
                raise HardwareSelectionError(
                    f"plan exceeds the host allocation on {node_id}"
                )
            headroom[ranks] = remaining
        copies = [integer(w["io_staging_bytes"], "worker I/O staging") for w in workers]
        cap = execution.max_staging_bytes
        if max(copies) > cap:
            raise HardwareSelectionError(
                "worker I/O exceeds the configured staging capacity"
            )
        # A wide allocation can hold the worker's entire staging allowance. For
        # a tighter fit, use the same per-rank initializer and copy sizes as startup.
        if cap >= Execution.from_dict(row["execution"]).max_staging_bytes and all(
            room >= len(ranks) * cap for ranks, room in headroom.items()
        ):
            return
        try:
            initial = plan_initialization_staging(
                self.packages,
                artifacts,
                model_from_bundle,
                layout,
                row["initialization"],
                request,
                cap,
            )
        except StagingLimitError as error:
            raise HardwareSelectionError(str(error)) from error
        staging = tuple(max(io, init) for io, init in zip(copies, initial, strict=True))
        if max(staging) > cap:
            raise HardwareSelectionError(
                "initialization exceeds the configured staging capacity"
            )
        for ranks, room in headroom.items():
            if sum(staging[r] for r in ranks) > room:
                raise HardwareSelectionError(
                    f"worker staging exceeds the allocation for ranks {ranks}"
                )

    def execution_for(
        self,
        setup: ResolvedSetup,
        *,
        resources: Resources | None = None,
        worker_resources: Sequence[Resources | None] = (),
        wait: bool = False,
        topology: Mapping[str, Sequence[int]] | None = None,
    ) -> NodeExecution:
        """Select hardware and return the direct or daemon execution backend."""
        if setup.config.has_automatic_memory():
            raise ValueError(
                "a run is created from settings with sized memory budgets; describe "
                "settings with an automatic (zero) budget first"
            )
        _, _, placement = self._select(
            setup,
            resources=resources,
            worker_resources=worker_resources,
            wait=wait,
            topology=topology,
        )
        if placement.uses_daemons:
            if self._daemon_execution is None:
                raise RuntimeError("daemon execution backend is not configured")
            return self._daemon_execution(self, placement)
        return DirectNodeExecution(self, placement)

    def describe(self, request: TrainingDescription) -> TrainingPreview:
        """Use the same CPU resolver; the caller owns the control-memory envelope.

        Automatic memory budgets are sized here, on the selected workers, and
        the preview's settings hold the sizes.
        """
        with checksum_cache(self.cache / "source-digests"):
            settings = request.config if request.config is not None else request.setup
            assert settings is not None
            registry = load_registry(self.packages)
            if request.prebuilt and request.config is not None:
                setup = resolve_plan_setup(registry, request.config)
            else:
                setup = resolve_training(
                    registry, local_model_source(settings, self.model_root)
                )
        inventory, selection, _ = self._select(
            setup,
            resources=request.resources,
            worker_resources=request.worker_resources,
            wait=True,
        )
        preview = setup.preview()
        if setup.config.has_automatic_memory():
            memory = setup.config.memory
            sized: dict[str, Origin] = {
                f"memory.{name}": "engine_default"
                for name in ("device_gib", "spill_gib")
                if getattr(memory, name) == 0
            }
            shared_mem, resolved_workers = resolve_worker_memories(
                setup.config,
                selection.workers,
                inventory,
                self._reserved_host(setup, selection.workers),
            )
            preview = replace(
                preview,
                config=replace(
                    preview.config,
                    memory=shared_mem,
                    workers=resolved_workers,
                    origins={**preview.config.origins, **sized},
                ),
            )
        return replace(
            preview,
            resources=selection.resources,
            hardware=selection.workers,
            worker_resources=selection.worker_resources,
        )
