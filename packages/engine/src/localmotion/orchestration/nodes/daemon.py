"""Independent assigned-node owner, registered through outbound service control."""

from __future__ import annotations

import json
import os
import shutil
import socket
import ssl
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from threading import RLock
from uuid import uuid4

from localmotion.orchestration.launch.admission import (
    NodeAdmission,
    NodeLease,
    ResourceRequest,
)
from localmotion.orchestration.launch.node_capacity import discover_capacity
from localmotion.orchestration.launch.processes import worker_command
from localmotion.training.components import load_registry
from localmotion_client._records import Value, integer, names
from localmotion_client.protocol.requests import identifier

from .exchange import ALLOWED_UPLOAD_PREFIXES, file_sha256
from .hardware import node_hardware
from .membership import Membership
from .ownership import NodeOwnership
from .protocol import Command, Join, Joined, NodeScope, Reconcile
from .transport import NodeTransport


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def _safe_job_relpath(relpath: str) -> Path:
    if (
        not isinstance(relpath, str)
        or not relpath
        or relpath.startswith("/")
        or "\\" in relpath
        or "\0" in relpath
    ):
        raise ValueError("invalid phase relative path")
    parts = Path(relpath).parts
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("phase relative path cannot escape job root")
    return Path(*parts)


def _tail_text(path: Path, max_bytes: int = 4096) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - max_bytes))
        return stream.read(max_bytes).decode("utf-8", errors="replace")


class DaemonAssignments:
    """Reserve/stop local resources and run installed phase/worker adapters."""

    def __init__(
        self,
        admission: NodeAdmission,
        *,
        work_root: Path | None = None,
        transport: NodeTransport | None = None,
        environment: Mapping[str, str] | None = None,
        model_root: Path | None = None,
        checkpoint_root: Path | None = None,
    ) -> None:
        self.admission = admission
        self._work_root = None if work_root is None else work_root.resolve()
        self._transport = transport
        self._environment = dict(environment or {})
        self._model_root = None if model_root is None else model_root.resolve()
        self._checkpoint_root = (
            None if checkpoint_root is None else checkpoint_root.resolve()
        )
        self._leases: dict[str, NodeLease] = {}
        self._active: tuple[str, ...] = ()
        self._stopped: set[str] = set()
        self._lock = RLock()
        self.closed = False

    def active(self) -> tuple[str, ...]:
        # A cleanup can wait on process exit. Heartbeats must not take that lock
        # or incorrectly lose the membership while unrelated work is healthy.
        return self._active

    def _run_phase(self, command: Command) -> Mapping[str, Value]:
        if self._work_root is None or self._transport is None:
            raise RuntimeError("node daemon lacks scratch root or transport for phases")
        with self._lock:
            if self.closed or command.assignment in self._stopped:
                raise RuntimeError("assignment ownership is stopping")
            lease = self._leases.get(command.assignment)
        if lease is None:
            raise ValueError("phase command requires an active claim")
        payload = command.payload
        phase_name = payload.get("phase")
        if phase_name not in ("build", "profile", "communicate"):
            raise ValueError("unsupported remote preparation phase")
        job_id = payload.get("job_id")
        if not isinstance(job_id, str):
            raise ValueError("phase requires job_id")
        identifier(job_id, "job ID")
        device_id = payload.get("device_id")
        if not isinstance(device_id, str) or device_id not in lease.request.devices:
            raise ValueError("phase device_id must be claimed by this assignment")
        rank = integer(payload.get("rank"), "phase rank")
        world_size = integer(payload.get("world_size"), "phase world_size", minimum=1)
        log_limit_bytes = integer(
            payload.get("log_limit_bytes", 64 << 20), "log_limit_bytes", minimum=1024
        )
        master_addr = payload.get("master_addr")
        master_port = payload.get("master_port")
        if world_size > 1 and (
            not isinstance(master_addr, str)
            or not master_addr
            or not isinstance(master_port, int)
            or not 0 < master_port < 65536
        ):
            raise ValueError("multi-worker phase requires master_addr and master_port")

        job_dir = (self._work_root / "jobs" / job_id).resolve()
        if not job_dir.is_relative_to(self._work_root):
            raise ValueError("invalid job directory")
        job_dir.mkdir(parents=True, exist_ok=True)
        log_dir = job_dir / "phase_logs" / f"{phase_name}-rank{rank}-{command.sequence}"
        log_dir.mkdir(parents=True, exist_ok=True)

        # Pull granted input files when absent or changed locally.
        inputs = payload.get("inputs", ())
        if not isinstance(inputs, (list, tuple)):
            raise ValueError("phase inputs must be a sequence")
        for item in inputs:
            if not isinstance(item, Mapping):
                raise ValueError("invalid phase input descriptor")
            file_id = item["file_id"]
            rel = item["relpath"]
            expected_sha = item["sha256"]
            size_bytes = item["size_bytes"]
            if (
                not isinstance(file_id, str)
                or not isinstance(rel, str)
                or not isinstance(expected_sha, str)
                or not isinstance(size_bytes, int)
            ):
                raise ValueError("malformed phase input descriptor")
            dest = (job_dir / _safe_job_relpath(rel)).resolve()
            if not dest.is_relative_to(job_dir):
                raise ValueError("phase input path escaped job directory")
            if dest.is_file():
                current_sha, _ = file_sha256(dest)
                if current_sha == expected_sha:
                    continue
            self._transport.download_file(
                command.assignment,
                command.scope,
                file_id,
                dest,
                expected_sha256=expected_sha,
                max_bytes=size_bytes,
            )

        raw_output_dirs = payload.get("output_dirs", ())
        if not isinstance(raw_output_dirs, (list, tuple)) or any(
            not isinstance(d, str) or f"{d}/" not in ALLOWED_UPLOAD_PREFIXES
            for d in raw_output_dirs
        ):
            raise ValueError("invalid phase output_dirs")
        output_dirs: tuple[str, ...] = tuple(
            d for d in raw_output_dirs if isinstance(d, str)
        )

        before: dict[str, tuple[int, int]] = {}
        for sub in output_dirs:
            sub_path = job_dir / sub
            if sub_path.is_dir():
                for candidate in sub_path.rglob("*"):
                    if candidate.is_file():
                        st = candidate.stat()
                        before[candidate.relative_to(job_dir).as_posix()] = (
                            st.st_mtime_ns,
                            st.st_size,
                        )

        child_env = {
            **self._environment,
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
        }
        if world_size > 1:
            child_env["MASTER_ADDR"] = str(master_addr)
            child_env["MASTER_PORT"] = str(master_port)
            child_env.setdefault("OMP_NUM_THREADS", "1")
            child_env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        if self._model_root is not None:
            child_env["LOCALMOTION_MODEL_ROOT"] = str(self._model_root)

        cmd = worker_command(
            f"localmotion.training.preparation.phases.{phase_name}",
            [job_dir],
            ranks=1,
        )
        process = lease.launch_command(
            cmd,
            devices=(device_id,),
            environment=child_env,
            directory=log_dir,
            cwd=job_dir,
            log_limit_bytes=log_limit_bytes,
        )
        returncode = process.wait()

        uploaded: list[Mapping[str, Value]] = []
        slot_index = 0
        for sub in output_dirs:
            sub_path = job_dir / sub
            if not sub_path.is_dir():
                continue
            for candidate in sorted(sub_path.rglob("*")):
                if not candidate.is_file():
                    continue
                relpath = candidate.relative_to(job_dir).as_posix()
                st = candidate.stat()
                if before.get(relpath) == (st.st_mtime_ns, st.st_size):
                    continue
                slot_id = f"p{command.sequence}r{rank}f{slot_index}"
                slot_index += 1
                sha, size = self._transport.upload_file(
                    command.assignment,
                    command.scope,
                    slot_id,
                    candidate,
                    relpath=relpath,
                )
                uploaded.append({"relpath": relpath, "sha256": sha, "size_bytes": size})

        for stream_name in ("stdout.log", "stderr.log"):
            log_file = log_dir / stream_name
            if log_file.is_file() and log_file.stat().st_size > 0:
                slot_id = f"p{command.sequence}r{rank}{stream_name.split('.')[0]}"
                relpath = f"logs/remote-{phase_name}-rank{rank}-{stream_name}"
                sha, size = self._transport.upload_file(
                    command.assignment,
                    command.scope,
                    slot_id,
                    log_file,
                    relpath=relpath,
                )
                uploaded.append({"relpath": relpath, "sha256": sha, "size_bytes": size})

        tail = ""
        if returncode != 0:
            tail = (
                _tail_text(log_dir / "stderr.log", 700)
                or _tail_text(log_dir / "stdout.log", 700)
            )[:800]
        return {
            "returncode": returncode,
            "uploaded": tuple(uploaded),
            "log_tail": tail,
        }

    def handle(self, command: Command) -> Mapping[str, Value]:
        if command.operation == "claim":
            payload = command.payload
            allowed_keys = {"devices", "host_bytes", "reserve_rendezvous_port"}
            if (
                not {"devices", "host_bytes"} <= set(payload)
                or not set(payload) <= allowed_keys
                or not isinstance(payload["devices"], Mapping)
            ):
                raise ValueError("claim requires complete device and host requirements")
            request = ResourceRequest(
                {
                    key: integer(value, "device bytes", minimum=1)
                    for key, value in payload["devices"].items()
                },
                integer(payload["host_bytes"], "host bytes"),
            )
            with self._lock:
                if self.closed or command.assignment in self._stopped:
                    raise RuntimeError("assignment ownership is stopping")
                if command.assignment in self._leases:
                    raise ValueError("assignment was already claimed")
                if len(self._stopped) + len(self._leases) >= 1024:
                    raise RuntimeError(
                        "assignment history is full; rejoin after cleanup"
                    )
                self._leases[command.assignment] = self.admission.reserve(request)
                self._active = tuple(self._leases)
            result: dict[str, Value] = {"claimed": True}
            if payload.get("reserve_rendezvous_port"):
                result["rendezvous_port"] = _free_tcp_port()
            return result
        if command.operation == "phase":
            return self._run_phase(command)
        if command.operation == "stop":
            cleanup_job = command.payload.get("cleanup_job")
            self.stop(command.assignment)
            if isinstance(cleanup_job, str) and self._work_root is not None:
                identifier(cleanup_job, "cleanup job ID")
                job_dir = (self._work_root / "jobs" / cleanup_job).resolve()
                if job_dir.is_relative_to(self._work_root) and job_dir.exists():
                    shutil.rmtree(job_dir, ignore_errors=True)
            return {"stopped": True}
        raise ValueError("node has no installed handler for this assignment operation")

    def stop(self, assignment: str) -> None:
        with self._lock:
            self._stopped.add(assignment)
            lease = self._leases.get(assignment)
            if lease is not None:
                lease.close()
                del self._leases[assignment]
                self._active = tuple(self._leases)

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self.admission.close()
            errors = []
            for assignment in tuple(self._leases):
                try:
                    self.stop(assignment)
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise BaseExceptionGroup(
                    "node daemon resources still require cleanup", errors
                )


class NodeDaemon:
    """One operator-supplied machine/step; discovery never uses SSH host lists.

    Construction is resource-free. ``serve`` holds node/device ownership locks,
    probes local assignment and joins the configured service. ``close`` fences
    new work and stops local children. Failed cleanup keeps ownership retryable.
    """

    def __init__(
        self,
        service_url: str,
        *,
        node_id: str,
        work_root: str | Path,
        token: str | None = None,
        pool: str = "default",
        workload_packages: Sequence[str] = ("localmotion-workloads",),
        worker_address: str | None = None,
        environment: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        host_bytes: int = 256 << 20,
        model_root: str | Path | None = None,
        checkpoint_root: str | Path | None = None,
    ) -> None:
        self.node_id = identifier(node_id, "node identity")
        self.root = Path(work_root).absolute()
        self.pool, self.worker_address = pool, worker_address
        self.model_root = None if model_root is None else Path(model_root).absolute()
        self.checkpoint_root = (
            None if checkpoint_root is None else Path(checkpoint_root).absolute()
        )
        self.packages = names(workload_packages, "component packages")
        self.host_bytes = integer(
            host_bytes, "node daemon host allowance", minimum=16 << 20
        )
        self.environment = dict(os.environ if environment is None else environment)
        credential = (
            self.environment.pop("LOCALMOTION_NODE_TOKEN", "")
            if token is None
            else token
        )
        self.environment.pop("LOCALMOTION_TOKEN", None)
        self.environment.pop("LOCALMOTION_NODE_TOKEN", None)
        self._membership = Membership(
            NodeTransport(service_url, credential, ssl_context=ssl_context)
        )
        self._locks: NodeOwnership | None = None
        self._assignments: DaemonAssignments | None = None
        self._incarnation = uuid4().hex
        self._served = False
        self.closed = False

    def _joined(self, joined: Joined) -> None:
        self._journal(joined.scope)

    def _journal(self, scope: NodeScope | None = None) -> None:
        # Write the attempt before Join. A restart can confirm old child exit
        # using ownership locks even when the Join response was never received.
        temporary = self.root / "membership.tmp"
        with temporary.open("w") as stream:
            json.dump(
                {
                    "incarnation": self._incarnation,
                    "scope": None if scope is None else scope.to_dict(),
                },
                stream,
                sort_keys=True,
            )
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.root / "membership.json")
        directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def serve(self) -> None:
        if self._served or self.closed:
            raise RuntimeError("node daemon can only serve once")
        self._served = True
        self._locks = NodeOwnership()
        try:
            self._locks.acquire("node:" + self.node_id)
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            previous_path = self.root / "membership.json"
            previous = None
            reconcile = None
            if previous_path.exists():
                with previous_path.open("rb") as stream:
                    raw = stream.read(4097)
                if len(raw) > 4096:
                    raise ValueError("saved membership exceeds its bound")
                journal = json.loads(raw)
                if not isinstance(journal, dict) or set(journal) != {
                    "incarnation",
                    "scope",
                }:
                    raise ValueError("invalid saved node membership journal")
                reconcile = Reconcile(journal["incarnation"])
                if journal["scope"] is not None:
                    previous = NodeScope.from_dict(journal["scope"])
            capacity = discover_capacity(
                environment=self.environment,
                root=self.root,
                reserved_host_bytes=self.host_bytes,
            )
            self._locks.acquire(*(f"device:{device.id}" for device in capacity.devices))
            if (
                reconcile is not None
                and self._membership.transport.exchange("reconcile", reconcile)
                != reconcile
            ):
                raise ValueError("node cleanup acknowledgement differs from journal")
            self._journal()
            admission = NodeAdmission(
                replace(capacity, node_id=self.node_id),
                guard_fds=self._locks.descriptors,
            )
            self._assignments = DaemonAssignments(
                admission,
                work_root=self.root,
                transport=self._membership.transport,
                environment=self.environment,
                model_root=self.model_root,
                checkpoint_root=self.checkpoint_root,
            )
            load_registry(self.packages)
            self._membership.run(
                Join(
                    self._incarnation,
                    node_hardware(admission, pool=self.pool),
                    self.packages,
                    self.worker_address,
                    previous,
                ),
                handle=self._assignments.handle,
                cleanup=self._assignments.close,
                assignments=self._assignments.active,
                joined=self._joined,
            )
        finally:
            self.close()

    def close(self) -> None:
        self._membership.stop.set()
        if self._assignments is not None:
            self._assignments.close()
        if self._locks is not None:
            self._locks.close()
        self.closed = True
