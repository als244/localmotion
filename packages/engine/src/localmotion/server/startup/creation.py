"""Configured local creation using the existing preparation and live-run engines."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from localmotion.checkpoint.file_digest import checksum_cache
from localmotion.diagnostics.progress import event, phase
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.admission import (
    NodeLease,
    ResourceRequest,
)
from localmotion.orchestration.launch.host_arena import HostArena, HostPartition
from localmotion.orchestration.launch.log_files import LogFiles
from localmotion.orchestration.launch.processes import worker_command
from localmotion.orchestration.nodes.selection import check_saved_topology
from localmotion.server.artifacts import ArtifactStore
from localmotion.server.live import LiveRun
from localmotion.server.plan_summaries import publish_summary
from localmotion.server.records.requests import RunIdentity
from localmotion.server.startup.conversion import prepare_state
from localmotion.server.startup.execution import (
    NodeExecution,
    PhaseRunner,
    WorkerNodeOwner,
    profiler_options,
)
from localmotion.server.startup.logs import LogReader, live_chunks, publish_logs
from localmotion.server.startup.progress import StartupLog
from localmotion.server.startup.records import load_creation
from localmotion.server.startup.reuse import grouped_build, stage_preparation_reuse
from localmotion.server.startup.weights import ResolvedWeights
from localmotion.training.components import load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.measurement_export import (
    export_measurements,
)
from localmotion.training.preparation.artifacts.receipts import admit_saved_bundle
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.offline.plans import (
    LOCAL_PLANS_MEDIA_TYPE,
    LocalPlans,
)
from localmotion.training.preparation.offline.reconciliation import (
    reconcile_local_plans,
)
from localmotion.training.preparation.phases.job import (
    BUNDLE_NAME,
    PreparationJob,
    measure_job,
    prepare_job,
)
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.preparation.planning.selection import require_host_memory
from localmotion.training.preparation.setup import (
    ResolvedSetup,
    resolve_plan_setup,
    resolve_training,
)
from localmotion.training.session.checkpoint import ResolvedCheckpoint
from localmotion.training.worker.resources import startup_metadata_bytes
from localmotion_client._records import Value
from localmotion_client.buffers import BufferLease
from localmotion_client.protocol.creation import TrainingCreation
from localmotion_client.protocol.preparation import PREPARATION_MEDIA_TYPE
from localmotion_client.protocol.progress import LogChunk, ProgressRequest
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.runs import CreationStage, RunInfo
from localmotion_client.protocol.training import ResolvedTraining

from .initialization import resolve_initialization
from .publication import preparation_files, publish_file, publish_metadata
from .workers import resolve_workers

if TYPE_CHECKING:
    from .configuration import LocalCreationFactory, LocalCreationLimits


class LocalCreation:
    """One resource-free factory result; RunJobs owns its thread and host envelope."""

    def __init__(self, factory: LocalCreationFactory, info: RunInfo) -> None:
        if (
            info.server_incarnation != factory.storage.incarnation
            or info.state != "preparing"
        ):
            raise ValueError("creation requires a fresh local server registration")
        self._factory, self.info = factory, info
        self.identity = RunIdentity(info.owner_id, info.session_id, info.run_id)
        self.run: LiveRun | None = None
        self._cancelled, self._starting, self._retiring = Event(), Lock(), Lock()
        self._started = self.closed = False
        self._pin: AbstractContextManager[ArtifactStore] | None = None
        self._artifacts: ArtifactStore | None = None
        self._arena: HostArena | None = None
        self._partitions: list[HostPartition] = []
        self._scratch: BufferLease | None = None
        self._directory: TemporaryDirectory[str] | None = None
        self._execution: NodeExecution | None = None
        self._phases: PhaseRunner | None = None
        self._layout_phase: tuple[PhaseRunner, int] | None = None
        self._worker_nodes: tuple[WorkerNodeOwner, ...] = ()
        self._conversion_lease: NodeLease | None = None
        self._conversion_logs: LogFiles | None = None
        self._startup_log = StartupLog()

    @property
    def _node(self) -> WorkerNodeOwner | None:
        return self._worker_nodes[0] if len(self._worker_nodes) == 1 else None

    def _active(self) -> None:
        if self._cancelled.is_set() or self.closed:
            raise RuntimeError("creation ownership has stopped")

    def logs(self, request: ProgressRequest) -> tuple[LogChunk, ...]:
        conversion = self._conversion_logs
        logs: dict[str, LogReader] = {"startup": self._startup_log}
        logs.update(self._phase_logs())
        for node in self._worker_nodes:
            logs.update({f"worker-{rank}": log for rank, log in node.logs.items()})
        if conversion is not None:
            logs["converting"] = conversion
        return live_chunks(logs, request)

    def _phase_logs(self) -> Mapping[str, LogFiles]:
        runner, layout = self._phases, self._layout_phase
        if runner is None:
            return {}
        if layout is None or runner is not layout[0]:
            return runner.logs
        return {
            f"{phase}-layout-{layout[1]}": log for phase, log in runner.logs.items()
        }

    def _archive_phase_logs(self) -> None:
        assert self._artifacts is not None
        for name, log in self._phase_logs().items():
            if not log.closed and log.directory.exists():
                publish_logs(self._artifacts, self.identity, name, log)

    def _progress(self, phase: str) -> None:
        self._active()
        if phase not in ("build", "measure", "communicate", "plan"):
            raise ValueError("creation cannot launch an execution recipe phase")
        self._factory.storage.catalog.progress(
            self.identity, cast(CreationStage, phase)
        )

    def _partition(self, size: int, count: int) -> HostPartition:
        assert self._arena is not None
        partition = self._arena.partition(size, count)
        self._partitions.append(partition)
        return partition

    def _admit_host(self, size: int, count: int, *, wait: bool) -> None:
        factory = self._factory
        if factory.base_host_bytes + size > factory.node.capacity.host_bytes:
            raise ValueError(
                "combined service and creation host demand cannot fit this node: "
                f"this run needs {_gib(size)} beside the service's "
                f"{_gib(factory.base_host_bytes)}; the node allows "
                f"{_gib(factory.node.capacity.host_bytes)}"
            )
        self._active()
        self._arena = HostArena(
            factory.node, size, count, wait=wait, cancelled=self._cancelled
        )

    def _release_host(self) -> None:
        for partition in self._partitions:
            partition.close()
        if self._arena is not None:
            self._arena.close()
        self._partitions.clear()
        self._arena = None

    def start(self) -> None:
        with (
            self._startup_log.reporter.activate(),
            checksum_cache(self._factory.cache / "source-digests"),
        ):
            self._start()

    def _start(self) -> None:
        if not self._starting.acquire(blocking=False):
            raise RuntimeError("creation is already in progress")
        try:
            self._active()
            if self._started:
                raise RuntimeError("creation only starts once")
            self._started = True
            factory, limits = self._factory, self._factory.limits
            self._pin = factory.storage.artifacts(self.identity.owner_id)
            self._artifacts = self._pin.__enter__()
            creation = load_creation(self._artifacts, self.info)
            execution = creation.config.execution
            profiler = (
                profiler_options(execution) if creation.kind == "training" else None
            )
            capture = ProfilerSettings.from_settings(profiler)
            with phase("Resolve installed training components"):
                registry = load_registry(factory.packages)
                setup = (
                    resolve_plan_setup(registry, creation.config)
                    if creation.build is not None
                    or (
                        creation.plans is not None
                        and creation.plans.media_type != LOCAL_PLANS_MEDIA_TYPE
                    )
                    else resolve_training(registry, config=creation.config)
                )
            checkpoint, weights_source, weights = resolve_initialization(
                self._artifacts, self.identity.session_id, creation, setup
            )
            ranks = setup.context.parallelism.world_size
            self._scratch = factory.disk.reserve(
                limits.preparation_disk_bytes, timeout=0
            )
            self._directory = TemporaryDirectory(prefix="creation-", dir=factory.root)
            root = Path(self._directory.name)
            saved = None
            if (
                creation.plans is not None
                and creation.plans.media_type != LOCAL_PLANS_MEDIA_TYPE
            ):
                # A self-contained Plan already knows which ranks shared hosts.
                # Read it once, before selecting the devices for this allocation.
                saved = self._load_plans(creation, setup, (), root)
            self._execution = factory.execution_for(
                setup,
                resources=creation.resources,
                worker_resources=creation.worker_resources,
                wait=creation.wait_for_resources,
                topology=saved[0].topology if saved is not None else None,
            )
            placement = self._execution.placement
            if profiler is not None and capture is not None:
                # Admission, all worker launches and capture barriers must agree
                # on the same global rank list, including on remote nodes.
                selected = execution.profiler_ranks(placement.nodes)
                profiler["ranks"] = selected
                capture = replace(capture, ranks=selected)
            if (
                capture is not None
                and capture.ranks != ()
                and self._execution.local_worker_host_arena
            ):
                # Resolve the installed executable before phases or device admission
                # when workers run on this service host. Daemon-backed runs verify
                # the collector on each compute node.
                replace(capture, executable=limits.profiler.executable).command(
                    (), output="unused"
                )
            devices = placement.devices
            for worker in placement.workers:
                event(
                    f"Worker {worker.rank}: {worker.node}/{worker.device.id}, "
                    f"{worker.device.gpu_type or 'GPU type unknown'}, "
                    f"{worker.device.capacity_bytes / (1 << 30):.1f} GiB"
                )
            self._active()
            if saved is not None:
                bundle, plans = saved
            elif creation.plans is None:
                prepared = self._prepare(creation, devices, root)
                if prepared is None:
                    return
                bundle, plans = prepared
            else:
                bundle, plans = self._load_plans(creation, setup, devices, root)
                check_saved_topology(bundle.topology, placement.nodes)
            saved_config = bundle.config
            if creation.plans is not None and saved_config != creation.config:
                bundle = bundle.with_initialization(creation.config)
            self._active()
            with phase("Validate Plan sources, layouts and memory"):
                plan_setup = (
                    setup
                    if setup.config == bundle.config
                    else resolve_plan_setup(registry, bundle.config)
                )
                family = admit_saved_bundle(bundle, plans.sha256, plan_setup)
                if creation.plans is not None or capture is not None:
                    # Check the extra collectors at admission, leaving training
                    # budgets and Plan selection independent of profiling.
                    require_host_memory(
                        family.plans,
                        family.memory,
                        self._execution.plan_host_limit(creation, capture),
                    )
            if saved_config.with_run_options(bundle.config.execution) != bundle.config:
                # Changed initialization must travel with the executable archive.
                # The worker launch carries the profiler and restore policy separately.
                path = root / BUNDLE_NAME
                path.unlink()
                bundle.save(path, max_bytes=limits.preparation_disk_bytes - 8192)
                plans = self._publish_file(path, "bundle")
                saved_config = bundle.config
            with phase("Publish Plan summaries"):
                publish_summary(self._artifacts, plans, family, saved_config)
            if creation.kind == "planning":
                factory.storage.catalog.planned(self.identity, plans)
                return
            if (
                checkpoint is not None
                and not checkpoint.manifest.info.plans.same_content(plans)
            ):
                checkpoint = self._convert_state(
                    checkpoint,
                    plans,
                    setup.initialization_config,
                    ranks,
                    root,
                    wait=creation.wait_for_resources,
                )
            initial_weights = None
            if weights_source is not None:
                initial_weights = self._convert_state(
                    weights_source,
                    plans,
                    setup.initialization_config,
                    ranks,
                    root,
                    wait=creation.wait_for_resources,
                )
            self._start_workers(
                creation,
                family,
                plans,
                checkpoint=checkpoint,
                weights_source=weights_source,
                initial_weights=initial_weights,
                weights=weights,
                devices=devices,
                root=root,
                profiler=profiler,
            )
        finally:
            self._startup_log.finish()
            self._starting.release()

    def _prepare(
        self,
        creation: TrainingCreation,
        devices: tuple[str, ...],
        root: Path,
    ) -> tuple[TrainingBundle, ArtifactRef] | None:
        """Run the existing phases and retire their owners before worker startup.

        Measurement-only requests publish their result and return without Plans.
        """
        factory, limits = self._factory, self._factory.limits
        assert self._artifacts is not None and self._execution is not None
        ranks = len(devices)
        job_root = root / "preparation"
        if self._execution.local_worker_host_arena:
            self._admit_host(
                limits.transfer_bytes + limits.preparation_host_bytes,
                2,
                wait=creation.wait_for_resources,
            )
            transfers = self._partition(limits.transfer_bytes, 16 * ranks + 32).budget
            phase_host: HostPartition | None = self._partition(
                limits.preparation_host_bytes, 1
            )
        else:
            self._admit_host(
                limits.transfer_bytes,
                1,
                wait=creation.wait_for_resources,
            )
            transfers = self._partition(limits.transfer_bytes, 16 * ranks + 32).budget
            phase_host = None

        def open_phases(admitted: Callable[[str], None]) -> PhaseRunner:
            assert self._execution is not None
            return self._execution.open_phases(
                creation=creation,
                root=root,
                transfers=transfers,
                phase_host=phase_host,
                admitted=admitted,
            )

        context = {
            "server_incarnation": factory.storage.incarnation,
            "devices": list(devices),
            **(
                {"nodes": list(self._execution.placement.nodes)}
                if self._execution.placement.uses_daemons
                else {}
            ),
        }
        host_limit = (
            None
            if creation.kind == "preparation"
            else self._execution.plan_host_limit(creation, None)
        )

        def measure(
            config: ResolvedTraining,
            destination: Path,
            disk: int,
            files: int,
            layout_index: int = 0,
            layouts: int = 1,
        ) -> None:
            def admitted(stage: str) -> None:
                self._active()
                if (stage == "measure" and layout_index == 0) or (
                    stage == "communicate" and layout_index + 1 == layouts
                ):
                    self._progress(stage)

            self._active()
            runner = open_phases(admitted)
            if layouts > 1:
                self._layout_phase = (runner, layout_index)
                event(f"Measure layout {layout_index + 1}/{layouts}")
            self._phases = runner
            self._active()
            measure_job(
                job_root,
                packages=factory.packages,
                config=config,
                environment=factory.environment,
                launch=self._phases,
            )
            self._active()
            participants = config.parallelism.world_size
            export_measurements(
                job_root,
                destination,
                max_disk_bytes=disk,
                max_files=files,
                context={
                    k: v[:participants] if isinstance(v, list) else v
                    for k, v in context.items()
                },
            )
            self._archive_phase_logs()
            self._phases.close()
            self._phases = None
            self._layout_phase = None

        exported = root / "measurements.lm"
        measured_layouts = False
        if creation.kind == "preparation" and creation.build is not None:
            with grouped_build(
                self._artifacts,
                creation.build,
                max_disk_bytes=limits.preparation_disk_bytes,
            ) as collection:
                if collection is not None:
                    if creation.config.preparation.reuse:
                        raise ValueError(
                            "supply either a saved build or reusable measurements"
                        )
                    from localmotion.training.preparation.prebuilt import (
                        measure_layouts,
                    )

                    self._publish_metadata(
                        "measure-layouts",
                        {
                            **self.identity.to_dict(),
                            "count": len(collection.manifest["variants"]),
                        },
                    )
                    measure_layouts(
                        collection,
                        root,
                        PreparationJob(tuple(factory.packages), creation.config),
                        measure=measure,
                        max_disk_bytes=limits.preparation_disk_bytes,
                        max_files=limits.max_preparation_files,
                    )
                    measured_layouts = True
        if not measured_layouts:
            stage_preparation_reuse(
                self._artifacts,
                factory.storage.catalog,
                creation.config,
                job_root,
                packages=factory.packages,
                context=context,
                max_disk_bytes=limits.preparation_disk_bytes,
                max_files=limits.max_preparation_files,
                host_limit_bytes=host_limit,
                prebuilt_directory=factory.prebuilt_directory,
                build=creation.build,
            )
            if creation.kind == "preparation":
                measure(
                    creation.config,
                    exported,
                    limits.preparation_disk_bytes,
                    limits.max_preparation_files,
                )
        if creation.kind == "preparation":
            self._active()
            reference = self._publish_file(
                exported, "measurements", media_type=PREPARATION_MEDIA_TYPE
            )
            factory.storage.catalog.prepared(self.identity, reference)
            return None
        self._phases = open_phases(self._progress)
        bundle = prepare_job(
            job_root,
            packages=factory.packages,
            config=creation.config,
            environment=factory.environment,
            launch=self._phases,
            host_limit_bytes=host_limit,
        )
        with phase("Publish prepared Plans and measurements"):
            self._check_files()
            plans = self._publish_file(job_root / BUNDLE_NAME, "bundle")
            self._archive_preparation()
        self._phases.close()
        self._phases = None
        # Decoded results belong to the registry's host envelope. All
        # temporary process/log owners retire before execution admission.
        self._release_host()
        return bundle, plans

    def _load_plans(
        self,
        creation: TrainingCreation,
        setup: ResolvedSetup,
        devices: tuple[str, ...],
        root: Path,
    ) -> tuple[TrainingBundle, ArtifactRef]:
        """Load uploaded Plans, reconciling CPU-planned layouts when requested."""
        factory, limits = self._factory, self._factory.limits
        assert self._artifacts is not None and creation.plans is not None
        job_root = root / "preparation"
        plans = creation.plans
        if self._artifacts.get(plans.id) != plans:
            raise ValueError("saved Plans are not in this owner's artifact storage")
        # Use the existing bounded immutable artifact stream. The archive
        # loader checks decompressed metadata/payload limits before decoding.
        if plans.size_bytes > limits.preparation_disk_bytes:
            raise ValueError("saved Plans exceed the preparation disk envelope")
        path = root / BUNDLE_NAME
        with self._artifacts.open(plans) as source, path.open("wb") as target:
            digest = hashlib.sha256()
            while block := source.read(64 << 10):
                target.write(block)
                digest.update(block)
        if digest.hexdigest() != plans.sha256:
            raise ValueError("saved Plans failed their content checksum")
        if plans.media_type == LOCAL_PLANS_MEDIA_TYPE:
            submitted = LocalPlans.load(path)
            path.unlink()  # Owned upload scratch; the original remains stored.
            if (
                submitted.config.with_run_options(creation.config.execution)
                != creation.config
            ):
                raise ValueError("local Plans differ from the resolved configuration")
            self._admit_host(
                limits.transfer_bytes + limits.preparation_host_bytes,
                1,
                wait=creation.wait_for_resources,
            )
            receipt = stage_preparation_reuse(
                self._artifacts,
                factory.storage.catalog,
                creation.config,
                job_root,
                packages=factory.packages,
                context={
                    "server_incarnation": factory.storage.incarnation,
                    "devices": list(devices),
                },
                max_disk_bytes=limits.preparation_disk_bytes,
                max_files=limits.max_preparation_files,
            )
            if receipt is None or not receipt["calibration_reused"]:
                raise ValueError(
                    "local Plans require compatible measured target calibration"
                )
            self._progress("plan")
            bundle, edits = reconcile_local_plans(
                submitted,
                job_root,
                capture_inventory(prepare_layouts(setup)),
            )
            bundle.save(job_root / BUNDLE_NAME)
            evidence = root / "local-planning.json"
            evidence.write_text(
                json.dumps(
                    {
                        "source": receipt["source"],
                        "submission": plans.to_dict(),
                        "edits": edits,
                        "local_rejections": dict(submitted.rejected),
                    },
                    sort_keys=True,
                )
            )
            if evidence.stat().st_size > 16 << 20:
                raise ValueError("local planning evidence exceeds its metadata bound")
            self._check_files()
            changes = self._publish_file(
                evidence, "local-planning", media_type="application/json"
            )
            plans = self._publish_file(job_root / BUNDLE_NAME, "bundle")
            self._publish_metadata(
                "local-planning",
                {
                    **self.identity.to_dict(),
                    "plans": plans.to_dict(),
                    "evidence": changes.to_dict(),
                },
            )
            self._archive_preparation()
            self._release_host()
        else:
            with phase("Decode saved Plans"):
                bundle = TrainingBundle.load(path)
        return bundle, plans

    def _start_workers(
        self,
        creation: TrainingCreation,
        family: PreparedPlans,
        plans: ArtifactRef,
        *,
        checkpoint: ResolvedCheckpoint | None,
        weights_source: ResolvedWeights | None,
        initial_weights: ResolvedWeights | None,
        weights: list[ArtifactRef],
        devices: tuple[str, ...],
        root: Path,
        profiler: Mapping[str, Value] | None,
    ) -> None:
        """Admit storage and start the one live run using the resolved Plans."""
        factory, limits = self._factory, self._factory.limits
        capture = ProfilerSettings.from_settings(profiler)
        execution = creation.config.execution
        ranks = len(devices)
        command_bytes, transfer_bytes, arena_bytes = _arena(
            limits, execution.max_staging_bytes, ranks
        )
        workers = resolve_workers(
            family,
            plans,
            self.identity,
            factory.storage.incarnation,
            ranks=ranks,
            profiler=profiler,
            weights=weights,
            checkpoint=checkpoint,
            weights_source=weights_source,
            initial_weights=initial_weights,
        )
        assert self._execution is not None
        worker_bytes = sum(
            limits.worker.peak_bytes(worker.startup) for worker in workers.values()
        )
        if capture is not None:
            worker_bytes += len(capture.selected(workers)) * limits.profiler.host_bytes
        if self._execution.local_worker_host_arena:
            self._admit_host(
                arena_bytes + worker_bytes, 5, wait=creation.wait_for_resources
            )
        else:
            self._admit_host(arena_bytes, 4, wait=creation.wait_for_resources)
        transfers = self._partition(transfer_bytes, 16 * ranks + 32).budget
        publication = self._partition(limits.publication_bytes, 3).budget
        metadata = self._partition(command_bytes, 2).budget
        uploads = self._partition(
            execution.max_staging_bytes, execution.max_pending_requests
        ).budget
        worker_host = (
            self._partition(worker_bytes, 1)
            if self._execution.local_worker_host_arena
            else None
        )
        self._worker_nodes = self._execution.build_worker_nodes(
            creation=creation,
            workers=workers,
            weights=weights,
            root=root,
            transfers=transfers,
            worker_host=worker_host,
            capture=capture,
        )
        self.run = LiveRun(
            factory.storage,
            self.identity,
            family,
            self._worker_nodes,
            plans=plans,
            history_id="history-" + uuid4().hex,
            checkpoint=checkpoint,
            parent_checkpoint=creation.checkpoint,
            root=root,
            metadata=metadata,
            uploads=uploads,
            publication=publication,
            disk=factory.disk,
        )
        self._active()
        with phase("Start training workers"):
            self.run.start(
                wait_for_resources=creation.wait_for_resources,
                startup_seconds=limits.worker_startup_seconds,
            )

    def _convert_state[Saved: (ResolvedCheckpoint, ResolvedWeights)](
        self,
        saved: Saved,
        plans: ArtifactRef,
        config: ResolvedTraining,
        world_size: int,
        root: Path,
        *,
        wait: bool,
    ) -> Saved:
        factory, limits = self._factory, self._factory.limits
        assert self._artifacts is not None
        if limits.preparation_host_bytes < 1 << 20:
            raise ValueError("saved-state conversion host envelope is too small")
        self._admit_host(
            limits.preparation_host_bytes + limits.transfer_bytes, 2, wait=wait
        )
        try:
            host = self._partition(limits.preparation_host_bytes, 1)
            transfers = self._partition(limits.transfer_bytes, 4).budget
            self._conversion_lease = factory.node.reserve(
                ResourceRequest({}, limits.preparation_host_bytes),
                host=host,
                cancelled=self._cancelled,
            )
            self._conversion_logs = LogFiles(
                self._conversion_lease,
                None,
                root=root,
                disk=factory.disk,
                memory=transfers,
                limit_bytes=limits.log_bytes,
            )
            factory.storage.catalog.progress(self.identity, "converting")
            child = self._conversion_lease.launch_host(
                lambda fd: worker_command(
                    "localmotion.training.worker.convert_checkpoint", (fd,)
                ),
                environment=factory.environment,
                directory=self._conversion_logs.directory,
                cwd=root,
                log_limit_bytes=limits.log_bytes,
            )
            return prepare_state(
                self._artifacts,
                saved,
                child,
                plans=plans,
                configuration=self.info.configuration,
                config=config,
                world_size=world_size,
                host_bytes=limits.preparation_host_bytes,
                root=root,
                memory=transfers,
                disk=factory.disk,
                max_disk_bytes=limits.preparation_disk_bytes,
                max_files=limits.max_preparation_files,
            )
        finally:
            self._retire_conversion()
            self._release_host()

    def _retire_conversion(self) -> None:
        if self._conversion_lease is not None:
            self._conversion_lease.close()
        if self._conversion_logs is not None:
            assert self._artifacts is not None
            references = self._conversion_logs.references()
            for reference in references.values():
                self._artifacts.put(reference, self._conversion_logs.open)
            self._publish_metadata(
                "conversion",
                {
                    **self.identity.to_dict(),
                    "phase": "converting",
                    "limit_bytes": self._conversion_logs.limit_bytes,
                    "streams": {
                        name: reference.to_dict()
                        for name, reference in references.items()
                    },
                },
            )
            self._conversion_logs.close()
            self._conversion_logs = None
        self._conversion_lease = None

    def _publish_file(
        self, path: Path, name: str, *, media_type: str = "application/octet-stream"
    ) -> ArtifactRef:
        assert self._artifacts is not None
        return publish_file(
            self._artifacts, self.identity, path, name, media_type=media_type
        )

    def _check_files(self) -> tuple[Path, ...]:
        return preparation_files(
            None
            if self._directory is None
            else Path(self._directory.name) / "preparation",
            max_files=self._factory.limits.max_preparation_files,
            max_disk_bytes=self._factory.limits.preparation_disk_bytes,
        )

    def interrupt(self) -> None:
        self._cancelled.set()
        errors = []
        stops: list[object] = [
            None if self._conversion_lease is None else self._conversion_lease.close,
            None if self._phases is None else self._phases.stop,
        ]
        if self.run is not None:
            stops.append(self.run.interrupt)
        else:
            stops.extend(node.stop for node in self._worker_nodes)
        for stop in stops:
            if callable(stop):
                try:
                    stop()
                except BaseException as error:
                    errors.append(error)
        if errors:
            raise BaseExceptionGroup(
                "creation participants still require shutdown", errors
            )

    def _publish_metadata(self, name: str, value: dict[str, object]) -> None:
        assert self._artifacts is not None
        publish_metadata(self._artifacts, self.identity, name, value)

    def _archive_preparation(self) -> None:
        if self._artifacts is not None:
            try:
                files = self._check_files()
            except ValueError:
                # A directory outside its envelope is refused for publication,
                # and that refusal may be what failed the creation. Retiring it
                # unpublished lets the directory be removed and the job end.
                files = ()
            for path in files:
                assert self._directory is not None
                relative = str(
                    path.relative_to(Path(self._directory.name) / "preparation")
                )
                ref = self._publish_file(path, relative)
                self._publish_metadata(
                    relative,
                    {
                        **self.identity.to_dict(),
                        "path": relative,
                        "artifact": ref.to_dict(),
                    },
                )
            self._archive_phase_logs()

    def close(self) -> None:
        with self._retiring:
            if self.closed:
                return
            if self._starting.locked():
                raise RuntimeError("join creation before retiring its artifacts")
            if self.run is not None:
                self.run.close()
            elif self._worker_nodes:
                for node in self._worker_nodes:
                    node.close()
            if self._phases is not None:
                self._phases.stop()
            self._retire_conversion()
            self._archive_preparation()
            if self._artifacts is not None:
                self._startup_log.finish()
                self._startup_log.publish(self._artifacts, self.identity)
            if self._phases is not None:
                self._phases.close()
            if self._directory is not None:
                self._directory.cleanup()
            self._phases = None
            self._worker_nodes = ()
            self._execution = None
            self._release_host()
            if self._scratch is not None:
                self._scratch.close()
            if self._artifacts is not None:
                assert self._pin is not None
                self._pin.__exit__(None, None, None)
                self._pin, self._artifacts = None, None
            self.closed = True


def reserved_host_bytes(
    limits: LocalCreationLimits, base_host_bytes: int, staging_bytes: int, ranks: int
) -> int:
    """Host memory a run holds on its node that no Plan decides, in bytes.

    The service's own memory, the run's arena, and each worker's fixed
    allowances; each worker's spill pool, staging and trace budget come on
    top.
    """
    return (
        base_host_bytes
        + _arena(limits, staging_bytes, ranks)[2]
        + ranks * limits.worker.fixed_bytes()
    )


def _arena(
    limits: LocalCreationLimits, staging_bytes: int, ranks: int
) -> tuple[int, int, int]:
    """A run's command buffers, transfer scratch and whole arena, in bytes."""
    command = 16 * (1 << 20) * ranks
    # Launch descriptors remain owned until worker exit. Keep their bound
    # separate from the configured streaming scratch, especially at DP8+.
    transfer = limits.transfer_bytes + startup_metadata_bytes(ranks)
    return (
        command,
        transfer,
        transfer + limits.publication_bytes + command + staging_bytes,
    )


def _gib(size: int) -> str:
    return f"{size / (1 << 30):.1f} GiB"
