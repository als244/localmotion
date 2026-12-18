"""Daemon-backed node execution for multi-node preparation and training runs.

All participating nodes in a daemon-backed run are driven uniformly through
registered ``NodeDaemon`` instances (D3, D13). CPU planning runs locally on the
service host using artifacts collected over ``NodeExchange``.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

from localmotion.artifacts.program import Program, is_finalized
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.host_arena import HostPartition
from localmotion.orchestration.launch.log_files import LogFiles
from localmotion.orchestration.launch.phases import PhaseInvocation, PhaseResult
from localmotion.orchestration.nodes.exchange import NodeExchange, file_sha256
from localmotion.orchestration.nodes.protocol import Command, Receipt
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.server.startup.execution import (
    PlacementSelection,
    WorkerNodeOwner,
)
from localmotion.training.preparation.artifacts.measurement_reuse import REUSE_NAME
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.compiled_reuse import (
    reuse_compiled_tasks,
)
from localmotion.training.preparation.capture.groups import capture_groups
from localmotion.training.preparation.phases.job import (
    JOB_NAME,
    PREBUILT_NAME,
    load_job,
)
from localmotion.training.worker.runtime import PreparedWorker
from localmotion_client._records import Value
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.creation import TrainingCreation
from localmotion_client.protocol.requests import ArtifactRef

if TYPE_CHECKING:
    from .configuration import LocalCreationFactory


_PHASE_OUTPUT_DIRS: Mapping[str, tuple[str, ...]] = {
    "build": ("programs", "failures"),
    "measure": ("programs", "measured", "failures"),
    "communicate": ("calibrated", "communication"),
}


class OrderedCommander:
    """Submit, wait, and retire node commands while preserving strict sequence order."""

    def __init__(self, registry: NodeRegistry) -> None:
        self._registry = registry
        self._lock = Lock()
        self._completed: dict[str, dict[int, Command]] = {}
        self._next_retire: dict[str, int] = {}

    def execute(
        self,
        node: str,
        assignment: str,
        operation: str,
        payload: Mapping[str, Value] | None = None,
        *,
        timeout: float | None = None,
    ) -> Receipt:
        command = self._registry.submit(node, assignment, operation, payload)
        try:
            receipt = self._registry.wait(node, command, timeout=timeout)
        finally:
            pass
        self._retire_when_ready(node, command)
        return receipt

    def _retire_when_ready(self, node: str, command: Command) -> None:
        with self._lock:
            done = self._completed.setdefault(node, {})
            done[command.sequence] = command
            # Advance any contiguous completed prefix in submission order.
            for seq in sorted(done):
                try:
                    self._registry.retire(node, done[seq])
                except ValueError:
                    break
                else:
                    del done[seq]


def _reuse_compiled_across_nodes(job_root: Path) -> None:
    """Adopt canonical representative compiled tasks across nodes on CPU (D7)."""
    root, _, inventory = load_job(job_root)
    groups = capture_groups(inventory)
    for peers in groups:
        if len(peers) <= 1:
            continue
        canonical_path = root / "programs" / f"{peers[0]}.lm"
        if not canonical_path.is_file():
            continue
        canonical = Program.load(canonical_path)
        if not is_finalized(canonical):
            continue
        for key in peers[1:]:
            path = root / "programs" / f"{key}.lm"
            if not path.is_file():
                continue
            program = Program.load(path)
            if not is_finalized(program):
                continue
            shared = reuse_compiled_tasks(program, canonical)
            if shared is not program:
                replace(
                    shared,
                    bindings={
                        **shared.bindings,
                        "allocation_coverage": allocation_coverage(
                            inventory.templates[key], shared
                        ),
                    },
                ).save(path)


def _phase_inputs(
    phase: str, job_root: Path, rank: int, rank_templates: set[str]
) -> list[tuple[str, Path]]:
    """Collect job_root files a rank's node daemon needs before starting ``phase``."""
    files: list[tuple[str, Path]] = []
    # load_job uses the Build manifest to select the same compatibility
    # checks on each remote worker as on the controller.
    for name in (JOB_NAME, PREBUILT_NAME, REUSE_NAME):
        candidate = job_root / name
        if candidate.is_file():
            files.append((name, candidate))
    if phase == "build":
        for key in sorted(rank_templates):
            for subdir in ("programs", "failures"):
                p = job_root / subdir / f"{key}.lm"
                if p.is_file():
                    files.append((f"{subdir}/{key}.lm", p))
    elif phase == "measure":
        for key in sorted(rank_templates):
            for subdir in ("programs", "measured", "failures"):
                p = job_root / subdir / f"{key}.lm"
                if p.is_file():
                    files.append((f"{subdir}/{key}.lm", p))
    elif phase == "communicate":
        for key in sorted(rank_templates):
            for subdir in (
                "programs",
                "measured",
                "calibrated",
                "communication",
                "failures",
            ):
                p = job_root / subdir / f"{key}.lm"
                if p.is_file():
                    files.append((f"{subdir}/{key}.lm", p))
    return files


class DaemonPhases:
    """Run build/measure/communicate on registered NodeDaemons and plan on CPU."""

    def __init__(
        self,
        factory: LocalCreationFactory,
        placement: PlacementSelection,
        registry: NodeRegistry,
        exchange: NodeExchange,
        commander: OrderedCommander,
        *,
        root: Path,
        admitted: Callable[[str], None],
        phase_timeout: float = 3600,
    ) -> None:
        self._factory = factory
        self._placement = placement
        self._registry = registry
        self._exchange = exchange
        self._commander = commander
        self._root = root
        self._admitted = admitted
        self._phase_timeout = phase_timeout
        self._job_id = "prep-" + uuid4().hex[:16]
        self._lock = Lock()
        self._stopped = Event()
        self._active: dict[str, str] = {}  # assignment -> node_id
        self._touched_nodes: set[str] = set()
        self.closed = False

    @property
    def logs(self) -> Mapping[str, LogFiles]:
        return MappingProxyType({})

    def __call__(self, invocation: PhaseInvocation) -> PhaseResult:
        if self._stopped.is_set() or self.closed:
            raise RuntimeError("remote phase runner has stopped")
        if invocation.phase == "plan":
            return self._run_local_plan(invocation)
        if invocation.phase not in _PHASE_OUTPUT_DIRS:
            raise ValueError(f"unsupported daemon phase: {invocation.phase}")
        return self._run_remote_phase(invocation)

    def _run_local_plan(self, invocation: PhaseInvocation) -> PhaseResult:
        self._admitted("plan")
        invocation.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**invocation.environment, "CUDA_VISIBLE_DEVICES": ""}
        with invocation.log_path.open("w") as log:
            result = subprocess.run(
                invocation.command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=invocation.root,
            )
        return PhaseResult(result.returncode, (invocation.log_path,))

    def _run_remote_phase(self, invocation: PhaseInvocation) -> PhaseResult:
        self._admitted(invocation.phase)
        limits = self._factory.limits
        if invocation.workers > len(self._placement.workers):
            raise ValueError("phase needs more workers than the selected placement")
        workers = self._placement.workers[: invocation.workers]
        world_size = len(workers)
        _, _, inventory = load_job(invocation.root)
        groups = capture_groups(inventory)
        templates_by_rank: dict[int, set[str]] = {w.rank: set() for w in workers}
        for peers in groups:
            for rank, key in enumerate(peers):
                if rank in templates_by_rank:
                    templates_by_rank[rank].add(key)

        rank0_node = workers[0].node
        distinct_nodes = {w.node for w in workers}
        master_addr: str | None = None
        if world_size > 1:
            master_addr = self._registry.worker_address(rank0_node)
            if master_addr is None:
                if len(distinct_nodes) == 1:
                    master_addr = "127.0.0.1"
                else:
                    raise ValueError(
                        f"multi-node preparation requires worker_address on "
                        f"rank 0 node {rank0_node!r}"
                    )

        assignments: dict[int, tuple[str, str, str]] = {}  # rank -> (node, dev, asgn)
        master_port: int | None = None
        invocation.log_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Claim every participating worker's GPU & host allowance.
            for worker in workers:
                if self._stopped.is_set():
                    raise RuntimeError("remote phase cancelled before claim")
                asgn = f"{self._job_id}-{invocation.phase}-r{worker.rank}"
                reserve_port = world_size > 1 and worker.rank == 0
                claim_payload: dict[str, Value] = {
                    "devices": {worker.device.id: worker.device.capacity_bytes},
                    "host_bytes": limits.preparation_host_bytes,
                    **({"reserve_rendezvous_port": True} if reserve_port else {}),
                }
                receipt = self._commander.execute(
                    worker.node, asgn, "claim", claim_payload, timeout=60
                )
                if receipt.error is not None:
                    raise RuntimeError(
                        f"node {worker.node} refused claim for worker {worker.rank}: "
                        f"{receipt.error}"
                    )
                with self._lock:
                    self._active[asgn] = worker.node
                    self._touched_nodes.add(worker.node)
                assignments[worker.rank] = (worker.node, worker.device.id, asgn)
                if reserve_port:
                    port = receipt.payload.get("rendezvous_port")
                    if not isinstance(port, int) or not 0 < port < 65536:
                        raise RuntimeError(
                            "rank 0 node failed to supply rendezvous port"
                        )
                    master_port = port

            # 2. Open exchange buckets and grant input files for each worker.
            phase_payloads: dict[int, dict[str, Value]] = {}
            for worker in workers:
                node_id, dev_id, asgn = assignments[worker.rank]
                self._exchange.open_assignment(
                    node_id,
                    asgn,
                    upload_root=invocation.root,
                    max_upload_bytes=limits.preparation_disk_bytes,
                    max_upload_files=limits.max_preparation_files,
                )
                input_specs: list[dict[str, Value]] = []
                for idx, (relpath, path) in enumerate(
                    _phase_inputs(
                        invocation.phase,
                        invocation.root,
                        worker.rank,
                        templates_by_rank[worker.rank],
                    )
                ):
                    file_id = f"in{idx}"
                    sha, size = file_sha256(path)
                    self._exchange.grant_path(
                        node_id, asgn, file_id, path, sha256=sha, size_bytes=size
                    )
                    input_specs.append(
                        {
                            "file_id": file_id,
                            "relpath": relpath,
                            "sha256": sha,
                            "size_bytes": size,
                        }
                    )
                phase_payloads[worker.rank] = {
                    "phase": invocation.phase,
                    "job_id": self._job_id,
                    "rank": worker.rank,
                    "world_size": world_size,
                    "device_id": dev_id,
                    "master_addr": master_addr,
                    "master_port": master_port,
                    "inputs": tuple(input_specs),
                    "output_dirs": _PHASE_OUTPUT_DIRS[invocation.phase],
                    "log_limit_bytes": limits.log_bytes,
                }

            # 3. Dispatch phase execution concurrently across all participating nodes.
            receipts: dict[int, Receipt] = {}
            errors: list[str] = []
            with ThreadPoolExecutor(
                max_workers=world_size, thread_name_prefix="remote-phase"
            ) as pool:
                futures = {
                    pool.submit(
                        self._commander.execute,
                        assignments[w.rank][0],
                        assignments[w.rank][2],
                        "phase",
                        phase_payloads[w.rank],
                        timeout=self._phase_timeout,
                    ): w.rank
                    for w in workers
                }
                failed = False
                for future in as_completed(futures):
                    rank = futures[future]
                    try:
                        receipt = future.result()
                        receipts[rank] = receipt
                        rank_failed = (
                            receipt.error is not None
                            or receipt.payload.get("returncode", 1) != 0
                        )
                    except Exception as error:
                        errors.append(f"worker {rank}: {error}")
                        rank_failed = True
                    if rank_failed and not failed:
                        failed = True
                        for other_future, other_rank in futures.items():
                            if other_rank != rank and not other_future.done():
                                peer_node, _, peer_asgn = assignments[other_rank]
                                with suppress(Exception):
                                    self._commander.execute(
                                        peer_node, peer_asgn, "stop", {}, timeout=15
                                    )

            log_lines: list[str] = []
            returncode = 0
            for rank in sorted(assignments):
                phase_receipt = receipts.get(rank)
                if phase_receipt is None:
                    returncode = 1
                    continue
                if phase_receipt.error is not None:
                    returncode = 1
                    errors.append(f"worker {rank}: {phase_receipt.error}")
                    continue
                rc = phase_receipt.payload.get("returncode", 1)
                if rc != 0:
                    returncode = int(rc) if isinstance(rc, int) else 1
                    tail = phase_receipt.payload.get("log_tail", "")
                    log_lines.append(f"--- worker {rank} (rc={returncode}) ---\n{tail}")
            if errors:
                returncode = returncode or 1
                log_lines.extend(errors)
            invocation.log_path.write_text(
                "\n".join(log_lines) + ("\n" if log_lines else "")
            )

            if returncode == 0 and invocation.phase == "build":
                _reuse_compiled_across_nodes(invocation.root)
            return PhaseResult(returncode, (invocation.log_path,))
        finally:
            self._release_assignments(assignments)

    def _release_assignments(
        self, assignments: Mapping[int, tuple[str, str, str]]
    ) -> None:
        for _, (node_id, _, asgn) in sorted(assignments.items()):
            try:
                self._commander.execute(node_id, asgn, "stop", {}, timeout=30)
            except Exception:
                pass
            finally:
                self._exchange.close_assignment(node_id, asgn)
                with self._lock:
                    self._active.pop(asgn, None)

    def stop(self) -> None:
        self._stopped.set()
        with self._lock:
            active = list(self._active.items())
        for asgn, node_id in active:
            with suppress(Exception):
                self._commander.execute(node_id, asgn, "stop", {}, timeout=15)

    def close(self) -> None:
        self.stop()
        with self._lock:
            nodes = list(self._touched_nodes)
            self._touched_nodes.clear()
        for node_id in nodes:
            asgn = f"{self._job_id}-cleanup"
            try:
                # Best-effort cleanup of job scratch directory on each node daemon.
                hw = self._registry.node_hardware(node_id)
                if hw.devices:
                    dev_id = hw.devices[0].id
                    rec = self._commander.execute(
                        node_id,
                        asgn,
                        "claim",
                        {"devices": {dev_id: 1}, "host_bytes": 1},
                        timeout=10,
                    )
                    if rec.error is None:
                        self._commander.execute(
                            node_id,
                            asgn,
                            "stop",
                            {"cleanup_job": self._job_id},
                            timeout=10,
                        )
            except Exception:
                pass
        self.closed = True


class DaemonNodeExecution:
    """Multi-node execution backend driving registered NodeDaemons uniformly."""

    def __init__(
        self,
        factory: LocalCreationFactory,
        placement: PlacementSelection,
        registry: NodeRegistry,
        exchange: NodeExchange,
        *,
        commander: OrderedCommander | None = None,
    ) -> None:
        if not placement.uses_daemons:
            raise ValueError("DaemonNodeExecution requires a daemon-backed placement")
        self._factory = factory
        self._placement = placement
        self._registry = registry
        self._exchange = exchange
        self._commander = commander or OrderedCommander(registry)

    @property
    def placement(self) -> PlacementSelection:
        return self._placement

    @property
    def local_worker_host_arena(self) -> bool:
        return False

    def plan_host_limit(
        self, creation: TrainingCreation, capture: ProfilerSettings | None
    ) -> int | None:
        limits = self._factory.limits
        ranks: dict[str, list[int]] = {}
        for worker in self._placement.workers:
            ranks.setdefault(worker.node, []).append(worker.rank)
        headrooms: list[int] = []
        for node_id, local_ranks in ranks.items():
            hw = self._registry.node_hardware(node_id)
            fixed = len(local_ranks) * (
                limits.worker.fixed_bytes()
                + creation.config.execution.max_staging_bytes
            )
            if capture is not None:
                fixed += len(capture.selected(local_ranks)) * limits.profiler.host_bytes
            headrooms.append(max(0, hw.host_capacity_bytes - fixed))
        return sum(headrooms) if headrooms else None

    def open_phases(
        self,
        *,
        creation: TrainingCreation,
        root: Path,
        transfers: BufferBudget,
        phase_host: HostPartition | None,
        admitted: Callable[[str], None],
    ) -> DaemonPhases:
        del creation, transfers, phase_host
        return DaemonPhases(
            self._factory,
            self._placement,
            self._registry,
            self._exchange,
            self._commander,
            root=root,
            admitted=admitted,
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
        del creation, worker_host
        from .daemon_workers import DaemonWorkerNode

        factory, limits = self._factory, self._factory.limits
        world_size = len(self._placement.workers)
        if world_size != len(workers):
            raise ValueError("daemon placement differs from prepared worker count")
        rank0_node = self._placement.workers[0].node
        distinct_nodes = list(dict.fromkeys(w.node for w in self._placement.workers))
        if distinct_nodes[0] != rank0_node:
            distinct_nodes.remove(rank0_node)
            distinct_nodes.insert(0, rank0_node)
        master_addr: str | None = None
        if world_size > 1:
            master_addr = self._registry.worker_address(rank0_node)
            if master_addr is None:
                if len(distinct_nodes) == 1:
                    master_addr = "127.0.0.1"
                else:
                    raise ValueError(
                        f"multi-node training requires worker_address on "
                        f"rank 0 node {rank0_node!r}"
                    )
        rendezvous: dict[str, int | str | None] = {
            "master_addr": master_addr,
            "master_port": None,
        }
        nodes: list[WorkerNodeOwner] = []
        for node_id in distinct_nodes:
            node_placements = [w for w in self._placement.workers if w.node == node_id]
            node_prepared = {w.rank: workers[w.rank] for w in node_placements}
            node_devices = {w.rank: w.device.id for w in node_placements}
            node_host = dict.fromkeys(node_prepared, limits.worker)
            nodes.append(
                DaemonWorkerNode(
                    node_id,
                    self._registry,
                    self._exchange,
                    self._commander,
                    node_prepared,
                    node_devices,
                    node_host,
                    world_size=world_size,
                    rendezvous=rendezvous,
                    packages=factory.packages,
                    weights=weights,
                    root=root,
                    disk=factory.disk,
                    memory=transfers,
                    log_limit_bytes=limits.log_bytes,
                    capture_limits=None if capture is None else limits.profiler,
                )
            )
        return tuple(nodes)
