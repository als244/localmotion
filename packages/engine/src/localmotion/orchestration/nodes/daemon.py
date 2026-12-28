"""Independent assigned-node owner, registered through outbound service control."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import socket
import ssl
import struct
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, RLock, Thread
from typing import Any, BinaryIO
from uuid import uuid4

from localmotion.orchestration.capture.files import (
    capture_worker_environment,
    check_capture_directory,
    require_capture_space,
)
from localmotion.orchestration.capture.nsight import (
    DEFAULT_EXECUTABLE,
    REPORT_NAME,
    normalize_report_name,
)
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.admission import (
    NodeAdmission,
    NodeLease,
    ResourceRequest,
)
from localmotion.orchestration.launch.connected import ConnectedProcess
from localmotion.orchestration.launch.diagnostics import exit_status
from localmotion.orchestration.launch.node_capacity import discover_capacity
from localmotion.orchestration.launch.processes import (
    training_worker_environment,
    worker_command,
)
from localmotion.orchestration.launch.row_hints import MAX_FRAMES, offer_rows
from localmotion.training.components import load_registry
from localmotion.training.worker.binary import _BINARY
from localmotion.training.worker.protocol import CODEC as WORKER_CODEC
from localmotion.training.worker.protocol import WorkerBoot, WorkerReply
from localmotion_client._records import Value, integer, names, number, text
from localmotion_client.protocol.captures import WINDOW_BYTES
from localmotion_client.protocol.requests import identifier
from localmotion_client.protocol.results import ArtifactIssue

from .exchange import ALLOWED_UPLOAD_PREFIXES, RELAY_SYNC_BIT, file_sha256
from .hardware import node_hardware
from .membership import Membership
from .ownership import NodeOwnership
from .protocol import Command, Join, Joined, NodeScope, Reconcile
from .transport import NodeTransport

_LOG = logging.getLogger(__name__)
_FRAME_PREFIX = struct.Struct("!I")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UPLINK_COALESCE_BYTES = 2 << 20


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


def _read_exact(
    stream: BinaryIO, size: int, *, allow_eof: bool = False
) -> bytes | None:
    buf = bytearray(size)
    offset = 0
    while offset < size:
        chunk = stream.read(min(size - offset, 64 << 10))
        if not chunk:
            if allow_eof and offset == 0:
                return None
            raise EOFError("worker control stream ended mid-frame")
        buf[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return bytes(buf)


def _write_all(stream: BinaryIO, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        written = stream.write(view[offset : offset + (64 << 10)])
        if not isinstance(written, int) or written <= 0:
            raise OSError("worker control stream write made no progress")
        offset += written
    stream.flush()


def _stage_worker_file(
    transport: NodeTransport,
    assignment: str,
    scope: NodeScope,
    item: Mapping[str, object],
    files_dir: Path,
    checkpoint_root: Path | None,
    *,
    prefetched: Path | None = None,
) -> None:
    file_id = item.get("file_id")
    key = item.get("key")
    expected_sha = item.get("sha256")
    size_bytes = item.get("size_bytes")
    if (
        not isinstance(file_id, str)
        or not isinstance(key, str)
        or not _HEX64.match(key)
        or not isinstance(expected_sha, str)
        or not _HEX64.match(expected_sha)
        or type(size_bytes) is not int
        or size_bytes < 0
    ):
        raise ValueError("malformed worker file descriptor")
    dest = files_dir / key
    if prefetched is not None:
        cached = prefetched / f"{key}-{expected_sha}"
        try:
            if cached.stat().st_size == size_bytes:
                cached.replace(dest)
                return
        except FileNotFoundError:
            pass
    if dest.is_file() and file_sha256(dest) == (expected_sha, size_bytes):
        return
    if checkpoint_root is not None:
        cached = checkpoint_root / f"{expected_sha}.shard"
        if cached.is_file() and file_sha256(cached) == (expected_sha, size_bytes):
            dest.unlink(missing_ok=True)
            try:
                os.link(cached, dest)
            except OSError:
                shutil.copy2(cached, dest)
            return
    transport.download_file(
        assignment,
        scope,
        file_id,
        dest,
        expected_sha256=expected_sha,
        max_bytes=size_bytes,
    )


def _write_worker_permit(outputs_dir: Path, item: Mapping[str, object]) -> None:
    name = item.get("name")
    content = item.get("content")
    if (
        not isinstance(name, str)
        or not name.endswith(".permit")
        or not _HEX64.match(name[:-7])
        or not isinstance(content, str)
    ):
        raise ValueError("malformed worker output permit descriptor")
    raw = content.encode("utf-8")
    if len(raw) > 4096:
        raise ValueError("worker output permit exceeds bound")
    dest = outputs_dir / name
    if dest.is_file():
        return
    tmp = outputs_dir / f".{name}.tmp"
    try:
        tmp.write_bytes(raw)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _upload_worker_outputs(
    transport: NodeTransport,
    assignment: str,
    scope: NodeScope,
    outputs: Path,
    reply: WorkerReply,
) -> WorkerReply:
    """Preserve the rank's confirmed execution effect across file-transfer errors."""
    if reply.status != "completed" or reply.saved is not None:
        return reply
    completed = reply
    for slot, ref in (("result", reply.result), ("trace", reply.trace)):
        if ref is None:
            continue
        key = hashlib.sha256(ref.id.encode()).hexdigest()
        data = outputs / f"{key}.data"
        try:
            transport.upload_file(
                assignment, scope, slot, data, relpath=f"outputs/{key}.data"
            )
        except Exception as error:
            message = f"Worker {slot} upload failed: {error}"[:1024]
            if slot == "result":
                completed = WorkerReply(
                    reply.ticket,
                    "failed",
                    "completed",
                    message=message,
                    execution_seconds=reply.execution_seconds,
                )
            elif completed.status == "completed":
                completed = replace(
                    completed,
                    trace=None,
                    trace_issue=ArtifactIssue("runtime_trace_failed", message, ref.id),
                )
        finally:
            data.unlink(missing_ok=True)
            (outputs / f"{key}.permit").unlink(missing_ok=True)
    return completed


@dataclass(frozen=True)
class _WorkerCapture:
    directory: Path
    progress_path: Path
    report_path: Path
    disk_bytes: int
    max_files: int
    scope: NodeScope


@dataclass
class _ManagedWorker:
    assignment: str
    rank: int
    worker_root: Path
    child: ConnectedProcess
    stop_event: Event
    downlink: Thread
    uplink: Thread
    capture: _WorkerCapture | None = None
    prefetch_group: str | None = None
    prefetch_bytes: int = 0
    prefetch_lock: Lock = field(default_factory=Lock)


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
        profiler_executable: str = DEFAULT_EXECUTABLE,
    ) -> None:
        self.admission = admission
        self._work_root = None if work_root is None else work_root.resolve()
        self._transport = transport
        self._environment = dict(environment or {})
        self._model_root = None if model_root is None else model_root.resolve()
        self._checkpoint_root = (
            None if checkpoint_root is None else checkpoint_root.resolve()
        )
        self._profiler_executable = text(
            profiler_executable, "installed collector executable"
        )
        self._leases: dict[str, NodeLease] = {}
        self._workers: dict[str, _ManagedWorker] = {}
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
        if phase_name not in ("build", "measure", "communicate"):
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

        # Each rank stages its own inputs and publishes only its own outputs.
        job_dir = (self._work_root / "jobs" / job_id / f"rank-{rank}").resolve()
        if not job_dir.is_relative_to(self._work_root):
            raise ValueError("invalid job directory")
        job_dir.mkdir(parents=True, exist_ok=True)
        log_dir = job_dir / "phase_logs" / f"{phase_name}-rank{rank}-{command.sequence}"
        log_dir.parent.mkdir(parents=True, exist_ok=True)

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
        with self._lock:
            stopped = command.assignment in self._stopped

        uploaded: list[Mapping[str, Value]] = []
        slot_index = 0
        if not stopped:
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
                    uploaded.append(
                        {"relpath": relpath, "sha256": sha, "size_bytes": size}
                    )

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

    def _start_worker(self, command: Command) -> Mapping[str, Value]:
        if self._work_root is None or self._transport is None:
            raise RuntimeError(
                "node daemon lacks scratch root or transport for workers"
            )
        with self._lock:
            if self.closed or command.assignment in self._stopped:
                raise RuntimeError("assignment ownership is stopping")
            lease = self._leases.get(command.assignment)
            if command.assignment in self._workers:
                raise ValueError("assignment already has a running worker")
        if lease is None:
            raise ValueError("worker command requires an active claim")

        payload = command.payload
        device_id = payload.get("device_id")
        if not isinstance(device_id, str) or device_id not in lease.request.devices:
            raise ValueError("worker device_id must be claimed by this assignment")
        rank = integer(payload.get("rank"), "worker rank")
        world_size = integer(payload.get("world_size"), "worker world_size", minimum=1)
        log_limit_bytes = integer(
            payload.get("log_limit_bytes", 64 << 20), "log_limit_bytes", minimum=1024
        )
        startup_timeout = payload.get("startup_timeout", 120)
        if not isinstance(startup_timeout, (int, float)) or startup_timeout <= 0:
            raise ValueError("worker startup_timeout must be positive")
        master_addr = payload.get("master_addr")
        master_port = payload.get("master_port")
        if world_size > 1 and (
            not isinstance(master_addr, str)
            or not master_addr
            or type(master_port) is not int
            or not 0 < master_port < 65536
        ):
            raise ValueError(
                "multi-worker training requires master_addr and master_port"
            )

        worker_root = (self._work_root / "workers" / command.assignment).resolve()
        if not worker_root.is_relative_to(self._work_root):
            raise ValueError("invalid worker directory")
        files_dir = worker_root / "files"
        outputs_dir = worker_root / "outputs"
        cache_dir = worker_root / "cache"
        logs_dir = worker_root / "logs"
        checksum_cache_dir = self._work_root / "source-digests"
        for directory in (files_dir, outputs_dir, cache_dir):
            directory.mkdir(parents=True, exist_ok=True)
        if self._checkpoint_root is not None:
            self._checkpoint_root.mkdir(parents=True, exist_ok=True)

        prefetch_group = payload.get("prefetch_group")
        prefetch_bytes = integer(
            payload.get("prefetch_bytes", 0), "input prefetch bytes"
        )
        if prefetch_group is not None:
            prefetch_group = identifier(prefetch_group, "input prefetch group")
            (worker_root / "prefetch").mkdir(exist_ok=True)

        startup_files = payload.get("startup_files", ())
        if not isinstance(startup_files, (list, tuple)):
            raise ValueError("worker startup_files must be a sequence")
        startup_keys: set[str] = set()
        for item in startup_files:
            if not isinstance(item, Mapping):
                raise ValueError("invalid worker startup file descriptor")
            _stage_worker_file(
                self._transport,
                command.assignment,
                command.scope,
                item,
                files_dir,
                self._checkpoint_root,
            )
            key = item.get("key")
            if isinstance(key, str):
                startup_keys.add(key)

        child_env = training_worker_environment(
            self._environment, rank=rank, world_size=world_size
        )
        if world_size > 1:
            child_env["MASTER_ADDR"] = str(master_addr)
            child_env["MASTER_PORT"] = str(master_port)
        if self._model_root is not None:
            child_env["LOCALMOTION_MODEL_ROOT"] = str(self._model_root)

        capture_settings: ProfilerSettings | None = None
        capture_state: _WorkerCapture | None = None
        shutdown_grace_seconds: float = 5.0
        raw_profiler = payload.get("profiler")
        if raw_profiler is not None:
            if not isinstance(raw_profiler, Mapping):
                raise ValueError("worker profiler configuration must be a mapping")
            raw_settings = raw_profiler.get("settings")
            if not isinstance(raw_settings, Mapping):
                raise ValueError("worker profiler configuration requires settings")
            profiler_settings = ProfilerSettings.from_settings(raw_settings)
            if profiler_settings is None:
                raise ValueError(
                    "worker profiler configuration requires active settings"
                )
            disk_bytes = integer(
                raw_profiler.get("disk_bytes"), "collector disk_bytes", minimum=1
            )
            max_files = integer(
                raw_profiler.get("max_files"), "collector max_files", minimum=1
            )
            finish_seconds = number(
                raw_profiler.get("finish_seconds"), "collector finalization seconds"
            )
            if not 1 <= finish_seconds <= 3600:
                raise ValueError(
                    "collector finalization allowance must be 1-3600 seconds"
                )
            capture_settings = replace(
                profiler_settings, executable=self._profiler_executable, output_dir=None
            )
            capture_dir = worker_root / "profiler"
            require_capture_space(worker_root, disk_bytes)
            capture_dir.mkdir(mode=0o700, exist_ok=True)
            (capture_dir / "tmp").mkdir(mode=0o700, exist_ok=True)
            progress_path = capture_dir / "window.json"
            report_path = capture_dir / REPORT_NAME
            # Verify the local collector executable exists before launching.
            capture_settings.command((), output=report_path.with_suffix(""))
            child_env = capture_worker_environment(child_env, capture_dir / "tmp")
            shutdown_grace_seconds = float(finish_seconds)
            capture_state = _WorkerCapture(
                directory=capture_dir,
                progress_path=progress_path,
                report_path=report_path,
                disk_bytes=disk_bytes,
                max_files=max_files,
                scope=command.scope,
            )

        def build_cmd(descriptor: int) -> list[str]:
            extra: tuple[object, ...] = (
                ()
                if capture_state is None
                else ("--profiler-progress", capture_state.progress_path)
            )
            base = worker_command(
                "localmotion.training.worker.bootstrap",
                (
                    "--control-fd",
                    descriptor,
                    "--files",
                    files_dir,
                    "--outputs",
                    outputs_dir,
                    "--cache",
                    cache_dir,
                    "--checksum-cache",
                    checksum_cache_dir,
                    *extra,
                ),
            )
            if capture_settings is None or capture_state is None:
                return base
            return capture_settings.command(
                base, output=capture_state.report_path.with_suffix("")
            )

        child = lease.launch(
            device_id,
            build_cmd,
            environment=child_env,
            directory=logs_dir,
            cwd=worker_root,
            log_limit_bytes=log_limit_bytes,
            startup_timeout=float(startup_timeout),
            shutdown_grace_seconds=shutdown_grace_seconds,
            wrapped=capture_state is not None,
        )
        # Service-side RelayedStream enforces startup_timeout; the daemon's
        # local AF_UNIX relay must stay open across idle gaps between steps.
        child.ready()

        transport = self._transport
        assignment = command.assignment
        scope = command.scope
        checkpoint_root = self._checkpoint_root
        stop_event = Event()
        first_sequence = 1 if payload.get("sequenced_worker_stream") is True else None

        @transport.worker_channel(assignment, "down")
        def run_downlink() -> None:
            buf = bytearray()
            sequence = first_sequence
            try:
                while not stop_event.is_set():
                    chunk, eof = transport.stream_down(
                        assignment, scope, sequence=sequence
                    )
                    if sequence is not None:
                        sequence += 1
                    if chunk:
                        buf.extend(chunk)
                        while len(buf) >= _FRAME_PREFIX.size:
                            (header,) = _FRAME_PREFIX.unpack(buf[: _FRAME_PREFIX.size])
                            if header & RELAY_SYNC_BIT:
                                size = header & ~RELAY_SYNC_BIT
                                total = _FRAME_PREFIX.size + size
                                if len(buf) < total:
                                    break
                                sync_raw = bytes(buf[_FRAME_PREFIX.size : total])
                                del buf[:total]
                                sync = json.loads(sync_raw)
                                sync_files = sync.get("files", ())
                                keep_keys = startup_keys | {
                                    f["key"]
                                    for f in sync_files
                                    if isinstance(f, Mapping)
                                    and isinstance(f.get("key"), str)
                                }
                                for existing in files_dir.iterdir():
                                    if existing.name not in keep_keys:
                                        existing.unlink(missing_ok=True)
                                for file_item in sync_files:
                                    _stage_worker_file(
                                        transport,
                                        assignment,
                                        scope,
                                        file_item,
                                        files_dir,
                                        checkpoint_root,
                                        prefetched=worker_root / "prefetch",
                                    )
                                for permit_item in sync.get("permits", ()):
                                    _write_worker_permit(outputs_dir, permit_item)
                            else:
                                size = header & ~_BINARY
                                total = _FRAME_PREFIX.size + size
                                if len(buf) < total:
                                    break
                                frame = bytes(buf[:total])
                                del buf[:total]
                                _write_all(child.stream, frame)
                    if eof:
                        if buf:
                            raise EOFError("controller stream ended mid-frame")
                        # The uplink may still be returning the final reply.
                        # The lease owns the full disconnect on stop.
                        child.close_input()
                        return
            except Exception:
                if not stop_event.is_set():
                    _LOG.exception(
                        "Controller-to-worker relay failed for rank %d", rank
                    )
            # A failed downlink or forced stop must wake both sides.
            with suppress(Exception):
                child.disconnect()

        @transport.worker_channel(assignment, "up")
        def run_uplink() -> None:
            pending = bytearray()
            sequence = first_sequence
            failed = False
            ready = False
            shard_tmp: Path | None = None
            shard_file: BinaryIO | None = None
            shard_digest: Any = None

            def flush_pending(*, eof: bool = False) -> None:
                nonlocal sequence
                if pending or eof:
                    data = bytes(pending)
                    pending.clear()
                    transport.stream_up(
                        assignment, scope, data, eof=eof, sequence=sequence
                    )
                    if sequence is not None:
                        sequence += 1

            def abort_shard() -> None:
                nonlocal shard_tmp, shard_file, shard_digest
                if shard_file is not None:
                    with suppress(Exception):
                        shard_file.close()
                    shard_file = None
                if shard_tmp is not None:
                    with suppress(Exception):
                        shard_tmp.unlink(missing_ok=True)
                    shard_tmp = None
                shard_digest = None

            try:
                while not stop_event.is_set():
                    prefix = _read_exact(
                        child.stream, _FRAME_PREFIX.size, allow_eof=True
                    )
                    if prefix is None:
                        break
                    (header,) = _FRAME_PREFIX.unpack(prefix)
                    if header & _BINARY:
                        size = header & ~_BINARY
                        if size == 0:
                            pending.extend(prefix)
                            if (
                                shard_file is not None
                                and shard_tmp is not None
                                and shard_digest is not None
                                and checkpoint_root is not None
                            ):
                                shard_file.flush()
                                shard_file.close()
                                shard_file = None
                                final_shard = (
                                    checkpoint_root
                                    / f"{shard_digest.hexdigest()}.shard"
                                )
                                shard_tmp.replace(final_shard)
                                shard_tmp = None
                                shard_digest = None
                            flush_pending()
                        else:
                            part = _read_exact(child.stream, size)
                            assert part is not None
                            if checkpoint_root is not None:
                                if shard_file is None:
                                    shard_tmp = (
                                        checkpoint_root
                                        / f".shard-{assignment}-{uuid4().hex[:8]}.tmp"
                                    )
                                    shard_file = shard_tmp.open("wb")
                                    shard_digest = hashlib.sha256()
                                shard_file.write(part)
                                assert shard_digest is not None
                                shard_digest.update(part)
                            pending.extend(prefix)
                            pending.extend(part)
                            if len(pending) >= _UPLINK_COALESCE_BYTES:
                                flush_pending()
                    else:
                        if pending:
                            flush_pending()
                        size = header
                        body = _read_exact(child.stream, size)
                        assert body is not None
                        record = WORKER_CODEC.decode(body)
                        if isinstance(record, WorkerBoot) and record.phase == "ready":
                            ready = True
                        if isinstance(record, WorkerReply):
                            delivered = _upload_worker_outputs(
                                transport, assignment, scope, outputs_dir, record
                            )
                            if delivered is not record:
                                body = WORKER_CODEC.encode(delivered)
                                prefix = _FRAME_PREFIX.pack(len(body))
                        pending.extend(prefix)
                        pending.extend(body)
                        flush_pending()
            except Exception:
                failed = True
                if not stop_event.is_set():
                    _LOG.exception(
                        "Worker-to-controller relay failed for rank %d", rank
                    )
            finally:
                abort_shard()
                if not ready and not stop_event.is_set():
                    # Make the exit status available before the controller
                    # receives EOF. Never diagnose a forced peer shutdown.
                    with suppress(Exception):
                        code = exit_status(child.process)
                        if code is not None:
                            report = logs_dir / "startup-exit"
                            report.write_text(str(code), encoding="ascii")
                            transport.upload_file(
                                assignment,
                                scope,
                                "startup-exit",
                                report,
                                relpath=f"logs/worker-rank{rank}-exit",
                                timeout=2,
                            )
                for stream_name in ("stdout", "stderr"):
                    log_file = logs_dir / f"{stream_name}.log"
                    if log_file.is_file() and log_file.stat().st_size > 0:
                        with suppress(Exception):
                            transport.upload_file(
                                assignment,
                                scope,
                                stream_name,
                                log_file,
                                relpath=f"logs/worker-rank{rank}-{stream_name}.log",
                            )
                with suppress(Exception):
                    if failed:
                        # The last write may have been accepted. Close the stream
                        # without publishing any additional worker bytes.
                        transport.stream_up(assignment, scope, b"", eof=True)
                    else:
                        flush_pending(eof=True)

        downlink = Thread(
            target=run_downlink, name=f"worker-down-{assignment}", daemon=True
        )
        uplink = Thread(target=run_uplink, name=f"worker-up-{assignment}", daemon=True)
        managed = _ManagedWorker(
            assignment=assignment,
            rank=rank,
            worker_root=worker_root,
            child=child,
            stop_event=stop_event,
            downlink=downlink,
            uplink=uplink,
            capture=capture_state,
            prefetch_group=prefetch_group,
            prefetch_bytes=prefetch_bytes,
        )
        with self._lock:
            if self.closed or assignment in self._stopped:
                child.close()
                raise RuntimeError("assignment ownership is stopping")
            self._workers[assignment] = managed
        downlink.start()
        uplink.start()
        return (
            {"started": True, "input_prefetch": True}
            if prefetch_group
            else {"started": True}
        )

    def _prefetch_inputs(self, command: Command) -> Mapping[str, Value]:
        entries = command.payload.get("workers")
        if not isinstance(entries, Mapping) or command.assignment not in entries:
            raise ValueError("input prefetch must name its assigned workers")
        with self._lock:
            anchor = self._workers[command.assignment]
            workers = {assignment: self._workers[assignment] for assignment in entries}
            if anchor.prefetch_group is None or any(
                worker.prefetch_group != anchor.prefetch_group
                for worker in workers.values()
            ):
                raise ValueError("input prefetch crosses run ownership")
        assert self._transport is not None
        for assignment, descriptions in entries.items():
            worker = workers[assignment]
            if not isinstance(descriptions, (list, tuple)):
                raise ValueError("invalid input prefetch descriptors")
            files: list[Mapping[str, object]] = []
            size = 0
            for description in descriptions:
                if not isinstance(description, Mapping):
                    raise ValueError("invalid input prefetch descriptor")
                size += integer(description.get("size_bytes"), "input bytes")
                files.append(description)
            if size > worker.prefetch_bytes:
                raise ValueError(
                    "input prefetch exceeds the worker's prepared batch size"
                )
            directory = worker.worker_root / "prefetch"
            # Concurrent uploads share one lookahead batch per rank. The
            # downlink atomically takes completed files by key and digest.
            with worker.prefetch_lock:
                for old in directory.iterdir():
                    old.unlink(missing_ok=True)
                with TemporaryDirectory(dir=directory) as name:
                    staging = Path(name)
                    for item in files:
                        _stage_worker_file(
                            self._transport,
                            assignment,
                            command.scope,
                            item,
                            staging,
                            None,
                        )
                    hints = []
                    for index, item in enumerate(files):
                        key, digest = str(item["key"]), str(item["sha256"])
                        path = directory / f"{key}-{digest}"
                        (staging / key).replace(path)
                        if index < MAX_FRAMES:
                            hints.append((path, digest))
                    offer_rows(worker.worker_root / "files", worker.rank, hints)
        return {"prefetched": True}

    def handle(self, command: Command) -> Mapping[str, Value]:
        if command.operation == "prefetch":
            return self._prefetch_inputs(command)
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
        if command.operation == "worker":
            return self._start_worker(command)
        if command.operation == "stop":
            cleanup_job = command.payload.get("cleanup_job")
            capture_receipt = self.stop(command.assignment)
            if isinstance(cleanup_job, str) and self._work_root is not None:
                identifier(cleanup_job, "cleanup job ID")
                job_dir = (self._work_root / "jobs" / cleanup_job).resolve()
                if job_dir.is_relative_to(self._work_root) and job_dir.exists():
                    shutil.rmtree(job_dir, ignore_errors=True)
            response: dict[str, Value] = {"stopped": True}
            if capture_receipt is not None:
                response["capture"] = capture_receipt
            return response
        raise ValueError("node has no installed handler for this assignment operation")

    def _finalize_worker_capture(self, worker: _ManagedWorker) -> dict[str, Value]:
        assert worker.capture is not None and self._transport is not None
        capture = worker.capture
        returncode = worker.child.process.returncode
        check_error: str | None = None
        window_uploaded = False
        report_uploaded = False
        try:
            check_capture_directory(
                capture.directory,
                max_files=capture.max_files,
                disk_bytes=capture.disk_bytes,
            )
            if capture.progress_path.is_file():
                if capture.progress_path.stat().st_size > WINDOW_BYTES:
                    raise ValueError("capture progress exceeds its metadata envelope")
                self._transport.upload_file(
                    worker.assignment,
                    capture.scope,
                    "capture_window",
                    capture.progress_path,
                    relpath=f"captures/{worker.assignment}/window.json",
                )
                window_uploaded = True
            normalize_report_name(capture.report_path)
            if capture.report_path.is_file():
                size = capture.report_path.stat().st_size
                if not 0 < size <= capture.disk_bytes:
                    raise ValueError("profiler report is empty or exceeds its envelope")
                self._transport.upload_file(
                    worker.assignment,
                    capture.scope,
                    "capture_report",
                    capture.report_path,
                    relpath=f"captures/{worker.assignment}/{REPORT_NAME}",
                )
                report_uploaded = True
        except Exception as error:
            check_error = (str(error).strip() or type(error).__name__)[:1024].rstrip()
        return {
            "returncode": returncode,
            "check_error": check_error,
            "window_uploaded": window_uploaded,
            "report_uploaded": report_uploaded,
        }

    def stop(self, assignment: str) -> dict[str, Value] | None:
        with self._lock:
            closing = self.closed
            self._stopped.add(assignment)
            lease = self._leases.get(assignment)
            if lease is None:
                return None
            worker = self._workers.get(assignment)
            if worker is not None:
                worker.stop_event.set()
        # A failed close can leave a live child. Keep the heartbeat claim and
        # worker handles available until a retry confirms the child has exited.
        lease.close()
        with self._lock:
            if self._leases.get(assignment) is not lease:
                return None
            del self._leases[assignment]
            self._active = tuple(self._leases)
            worker = self._workers.pop(assignment, None)
        if worker is None:
            return None
        capture_receipt: dict[str, Value] | None = None
        try:
            worker.uplink.join(timeout=5.0)
            worker.downlink.join(timeout=5.0)
            if (
                worker.capture is not None
                and not closing
                and self._transport is not None
            ):
                capture_receipt = self._finalize_worker_capture(worker)
        finally:
            shutil.rmtree(worker.worker_root, ignore_errors=True)
        return capture_receipt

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
    """Compute-node daemon that registers one machine with a coordinating `Server`.

    Construction acquires no resources. `serve` acquires local node and device
    ownership locks, probes assigned GPUs and host memory, reconciles any
    journaled prior incarnation, and maintains an authenticated outbound
    membership with the service. `close` fences new work and stops local
    children.

    Parameters
    ----------
    service_url : str
        Origin URL of the coordinating `Server` (HTTPS for remote nodes;
        loopback HTTP is accepted on the same host).
    node_id : str
        Stable node identity authorized by the service's `NodeTokens`.
    work_root : str or path
        Private directory for the membership journal, phase scratch, and
        worker staging on this node.
    token : str, optional
        Node bearer credential. Defaults to ``LOCALMOTION_NODE_TOKEN`` in
        ``environment``.
    pool : str, default "default"
        Compute pool name authorized for this node.
    workload_packages : sequence of str, default ("localmotion-workloads",)
        Installed component packages enabled on this compute node.
    worker_address : str, optional
        IP address or hostname peer workers use to establish direct NCCL/Gloo
        collectives with this node. Required on rank 0 for multi-node runs.
    environment : mapping of str to str, optional
        Environment inherited by local probes, phases, and workers (for
        example ``NCCL_SOCKET_IFNAME`` and ``GLOO_SOCKET_IFNAME``). Defaults
        to ``os.environ`` without service/node tokens.
    ssl_context : ssl.SSLContext, optional
        Client TLS context verifying the service's certificate and hostname.
    host_bytes : int, default 256 MiB
        Host memory allowance reserved for the daemon process itself.
    model_root : str or path, optional
        Optional local directory of read-only pretrained checkpoints.
    checkpoint_root : str or path, optional
        Optional local directory caching verified checkpoint shards by
        SHA-256 for fast local restore without a shared filesystem.
    profiler_executable : str, default "nsys"
        Installed execution profiler executable on this compute node, as
        a path or name looked up on ``PATH``.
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
        profiler_executable: str = DEFAULT_EXECUTABLE,
    ) -> None:
        self.node_id = identifier(node_id, "node identity")
        self.root = Path(work_root).absolute()
        self.pool, self.worker_address = pool, worker_address
        self.model_root = None if model_root is None else Path(model_root).absolute()
        self.checkpoint_root = (
            None if checkpoint_root is None else Path(checkpoint_root).absolute()
        )
        self.profiler_executable = text(
            profiler_executable, "installed collector executable"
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
        self._serving = False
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
        """Register this compute node and serve commands until closed."""
        if self._served or self.closed:
            raise RuntimeError("node daemon can only serve once")
        self._served = self._serving = True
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
                profiler_executable=self.profiler_executable,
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
            self._serving = False
            self.close()

    def close(self) -> None:
        """Stop local assignments, release ownership locks, and end membership."""
        self._membership.stop.set()
        if self._assignments is not None:
            self._assignments.close()
        if self._locks is not None:
            self._locks.close()
        if not self._serving:
            self._membership.transport.close()
        self.closed = True
