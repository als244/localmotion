"""Remote training worker owner relaying the worker protocol over NodeDaemon."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import logging
import struct
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, RLock
from time import monotonic
from types import MappingProxyType
from typing import Any, BinaryIO, Literal, Self, cast
from uuid import uuid4

from localmotion.orchestration.capture.files import (
    CaptureHandle,
    CaptureOutcome,
    CollectorLimits,
)
from localmotion.orchestration.capture.progress import read_progress
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.connected import ConnectedProcess
from localmotion.orchestration.launch.diagnostics import startup_detail
from localmotion.orchestration.launch.file_grants import (
    FileGrant,
    FileGrants,
    LocalSource,
    resolve_file,
)
from localmotion.orchestration.launch.file_grants import _key as _grant_key
from localmotion.orchestration.launch.log_files import LogFiles
from localmotion.orchestration.launch.publication import (
    OutputFiles,
    _open_regular,
    output_permit_path,
)
from localmotion.orchestration.launch.staging import COPY_BYTES, FileDelivery
from localmotion.orchestration.nodes.exchange import (
    RELAY_SYNC_BIT,
    NodeExchange,
    RelayChannel,
    UploadedFile,
)
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.training.inputs.spool import SpooledFrame
from localmotion.training.worker.binary import _BINARY
from localmotion.training.worker.channel import write_message
from localmotion.training.worker.launch import WorkerProcess
from localmotion.training.worker.protocol import CODEC as WORKER_CODEC
from localmotion.training.worker.protocol import WorkerCall, WorkerLaunch, ticket
from localmotion.training.worker.requests import NodeFiles
from localmotion.training.worker.resources import (
    WorkerHost,
    startup_metadata_bytes,
    worker_request,
)
from localmotion.training.worker.runtime import PreparedWorker
from localmotion.training.worker.startup import WorkerStartupConnection
from localmotion_client._records import Value, integer
from localmotion_client.buffers import BufferBudget, BufferLease
from localmotion_client.protocol.captures import (
    PROFILER_MEDIA_TYPE,
    WINDOW_BYTES,
    ProfilerWindow,
)
from localmotion_client.protocol.requests import ArtifactRef

from .daemon_execution import OrderedCommander

_FRAME_PREFIX = struct.Struct("!I")


def _worker_permits(root: Path, call: WorkerCall) -> list[dict[str, str]]:
    current = ticket(call)
    output_ids = [current.output_id("result")]
    if call.request.runtime_trace:
        output_ids.append(current.output_id("trace"))
    permits = []
    for artifact_id in output_ids:
        path = output_permit_path(root, artifact_id)
        try:
            content = path.read_text("utf-8")
        except FileNotFoundError:
            continue
        permits.append({"name": path.name, "content": content})
    return permits


class RelayedStream(io.RawIOBase):
    """BinaryIO stream bridging worker connections to a RelayChannel."""

    def __init__(
        self,
        relay: RelayChannel,
        *,
        registry: NodeRegistry,
        startup_timeout: float = 120,
        on_worker_call: Callable[[WorkerCall], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._relay = relay
        self._registry = registry
        self._startup_deadline: float | None = monotonic() + startup_timeout
        self._on_worker_call = on_worker_call
        self._out_buf = bytearray()
        self._closed = False

    def clear_startup_deadline(self) -> None:
        self._startup_deadline = None

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    @property
    def closed(self) -> bool:
        return self._closed

    def _read_chunk(self, size: int) -> bytes:
        while True:
            if self._closed:
                return b""
            wait = 1.0
            if self._startup_deadline is not None:
                remaining = self._startup_deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("worker startup timed out")
                wait = min(wait, remaining)
            try:
                return self._relay.read_up(size, timeout=wait)
            except TimeoutError:
                self._registry.expire_stale()
                if (
                    self._startup_deadline is not None
                    and monotonic() >= self._startup_deadline
                ):
                    raise TimeoutError("worker startup timed out") from None

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        return self._read_chunk(size)

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        if not len(view):
            return 0
        chunk = self._read_chunk(len(view))
        n = len(chunk)
        if n:
            view[:n] = chunk
        return n

    def write(self, data: Any) -> int:
        if self._closed:
            raise ValueError("I/O operation on closed stream")
        raw = bytes(data)
        if not raw:
            return 0
        self._out_buf.extend(raw)
        while len(self._out_buf) >= _FRAME_PREFIX.size:
            (header,) = _FRAME_PREFIX.unpack(self._out_buf[: _FRAME_PREFIX.size])
            size = header & ~_BINARY
            total = _FRAME_PREFIX.size + size
            if len(self._out_buf) < total:
                break
            frame = bytes(self._out_buf[:total])
            del self._out_buf[:total]
            if not (header & _BINARY) and self._on_worker_call is not None:
                record = WORKER_CODEC.decode(frame[_FRAME_PREFIX.size :])
                if isinstance(record, WorkerCall):
                    sync = self._on_worker_call(record)
                    if sync:
                        sync_bytes = json.dumps(sync, separators=(",", ":")).encode(
                            "utf-8"
                        )
                        sync_frame = (
                            _FRAME_PREFIX.pack(RELAY_SYNC_BIT | len(sync_bytes))
                            + sync_bytes
                        )
                        frame = sync_frame + frame
            self._relay.write_down(frame)
        return len(raw)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._relay.close_down()


class _RemoteChild:
    """Minimal child handle matching ConnectedProcess.ready() for start_processes."""

    def __init__(self, stream: RelayedStream) -> None:
        self.stream = stream
        self._ready = False
        self.closed = False

    def ready(self) -> None:
        if self.closed or self._ready:
            raise RuntimeError("remote worker channel is closed or already ready")
        self.stream.clear_startup_deadline()
        self._ready = True

    def close(self) -> None:
        if not self.closed:
            self.stream.close()
            self.closed = True


class RemoteCapture:
    """Controller-side profiler capture handle backed by daemon-uploaded files."""

    def __init__(
        self,
        settings: ProfilerSettings,
        limits: CollectorLimits,
        *,
        artifact_id: str,
        disk: BufferBudget,
        memory: BufferBudget,
    ) -> None:
        self.settings = settings
        self.limits = limits
        self._artifact_id = artifact_id
        self._memory = memory.reserve(4096 + 4 * WINDOW_BYTES + COPY_BYTES, timeout=0)
        try:
            self._disk = disk.reserve(limits.disk_bytes, timeout=0)
        except BaseException:
            self._memory.close()
            raise
        self._lock = RLock()
        self._outcome: CaptureOutcome | None = None
        self._report_path: Path | None = None
        self.closed = False

    def finalize(
        self,
        receipt_payload: Mapping[str, Value] | None,
        uploads: Mapping[str, UploadedFile],
    ) -> None:
        with self._lock:
            if self._outcome is not None or self.closed:
                return
            window = ProfilerWindow(
                self.settings.start_step,
                self.settings.num_steps,
                "missing",
                error="Worker produced no capture progress.",
            )
            reference: ArtifactRef | None = None
            report_path: Path | None = None
            status: Literal["ready", "failed", "missing"]
            error: str | None
            try:
                if receipt_payload is None:
                    raise ValueError("Node daemon did not confirm collector exit.")
                capture_info = receipt_payload.get("capture")
                if not isinstance(capture_info, Mapping):
                    raise ValueError("Node daemon omitted collector exit confirmation.")
                check_error = capture_info.get("check_error")
                if isinstance(check_error, str) and check_error:
                    raise ValueError(check_error)
                window_upload = uploads.get("capture_window")
                if window_upload is not None:
                    window = read_progress(window_upload.path)
                    if (window.start_step, window.num_steps) != (
                        self.settings.start_step,
                        self.settings.num_steps,
                    ):
                        raise ValueError(
                            "capture progress differs from the selected window"
                        )
                report_upload = uploads.get("capture_report")
                if report_upload is not None:
                    if not 0 < report_upload.size_bytes <= self.limits.disk_bytes:
                        raise ValueError(
                            "profiler report is empty or exceeds its envelope"
                        )
                    reference = ArtifactRef(
                        self._artifact_id,
                        report_upload.sha256,
                        report_upload.size_bytes,
                        PROFILER_MEDIA_TYPE,
                    )
                    report_path = report_upload.path
                returncode = capture_info.get("returncode")
                if returncode != 0:
                    status, error = "failed", "Collector did not exit successfully."
                elif reference is None:
                    status, error = "missing", "Collector produced no profiler report."
                elif window.state != "complete" or window.history_id is None:
                    status, error = (
                        "failed",
                        "Worker did not confirm the complete selected update window.",
                    )
                else:
                    status, error = "ready", None
            except (OSError, ValueError) as error_value:
                status, reference, report_path = "failed", None, None
                error = (str(error_value).strip() or type(error_value).__name__)[
                    :1024
                ].rstrip()
            self._report_path = report_path
            self._outcome = CaptureOutcome(window, status, reference, error)

    def outcome(self) -> CaptureOutcome:
        with self._lock:
            if self.closed or self._outcome is None:
                raise RuntimeError("collector producers have not confirmed termination")
            return self._outcome

    def open(self, reference: ArtifactRef) -> AbstractContextManager[BinaryIO]:
        with self._lock:
            if self.outcome().report != reference or self._report_path is None:
                raise ValueError("capture reference differs from finalized content")
            return _open_regular(self._report_path)

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self._disk.close()
            self._memory.close()
            self.closed = True


def _startup_detail(files: Mapping[str, UploadedFile]) -> str:
    code = None
    if report := files.get("startup-exit"):
        with suppress(OSError, ValueError), _open_regular(report.path) as stream:
            code = int(stream.read(16))
    stderr = files.get("stderr")
    return startup_detail(code, stderr.path if stderr else None)


class DaemonWorkerNode:
    """One remote `NodeDaemon`'s worker subset, implementing `WorkerNodeOwner`."""

    def __init__(
        self,
        node_id: str,
        registry: NodeRegistry,
        exchange: NodeExchange,
        commander: OrderedCommander,
        prepared: Mapping[int, PreparedWorker],
        devices: Mapping[int, str],
        host: Mapping[int, WorkerHost],
        *,
        world_size: int,
        rendezvous: dict[str, int | str | None],
        packages: Sequence[str],
        weights: Sequence[ArtifactRef] = (),
        root: Path,
        disk: BufferBudget,
        memory: BufferBudget,
        log_limit_bytes: int = 64 << 20,
        capture_limits: CollectorLimits | None = None,
    ) -> None:
        if (
            not prepared
            or prepared.keys() != devices.keys()
            or prepared.keys() != host.keys()
        ):
            raise ValueError(
                "daemon workers require matching ranks, devices and host allowances"
            )
        if len(set(devices.values())) != len(devices):
            raise ValueError("physical worker devices cannot be repeated")
        if any(rank != worker.startup.scope.rank for rank, worker in prepared.items()):
            raise ValueError(
                "prepared worker identities differ from assigned logical ranks"
            )
        captures = [
            ProfilerSettings.from_settings(
                worker.bindings.setup.config.execution.profiler
            )
            for worker in prepared.values()
        ]
        self._capture_settings = captures[0]
        if any(settings != self._capture_settings for settings in captures):
            raise ValueError("node workers disagree on profiler settings")
        if (self._capture_settings is None) != (capture_limits is None):
            raise ValueError("measured workers require explicit collector allowances")
        self._capture_limits = capture_limits
        self._launches = {
            rank: WorkerLaunch(
                worker.startup,
                packages,
                weights,
                worker.restore,
                worker.initial_weights,
                execution=worker.bindings.setup.config.execution,
            )
            for rank, worker in sorted(prepared.items())
        }
        for launch in self._launches.values():
            WORKER_CODEC.encode(launch)

        self._node_id = node_id
        self._registry = registry
        self._exchange = exchange
        self._commander = commander
        self._prepared = MappingProxyType(dict(prepared))
        self._devices = MappingProxyType(dict(devices))
        self._host = MappingProxyType(dict(host))
        self._world_size = world_size
        self._rendezvous = rendezvous
        self._parent = root.resolve()
        self._disk = disk
        self._memory = memory
        self._log_limit = integer(log_limit_bytes, "per-stream log bytes")
        self._lock, self._busy = RLock(), Lock()
        self._metadata: BufferLease | None = None
        self._directory: TemporaryDirectory[str] | None = None
        self._delivery: FileDelivery | None = None
        self._grants: FileGrants | None = None
        self._grant: FileGrant | None = None
        self._outputs: OutputFiles | None = None
        self._files: NodeFiles | None = None
        self._assignments: dict[int, str] = {}
        self._prefetch_ranks: set[int] = set()
        self._relays: dict[int, RelayChannel] = {}
        self._streams: dict[int, RelayedStream] = {}
        self._processes: dict[int, WorkerProcess] = {}
        self._captures: dict[int, RemoteCapture] = {}
        self._started = self._stopping = self.launched = self.closed = False

    @property
    def prepared(self) -> Mapping[int, PreparedWorker]:
        return self._prepared

    @property
    def files(self) -> NodeFiles:
        if not self.launched or self.closed or self._files is None:
            raise RuntimeError("daemon worker file services are not available")
        return self._files

    @property
    def logs(self) -> Mapping[int, LogFiles]:
        return MappingProxyType({})

    @property
    def captures(self) -> Mapping[int, CaptureHandle]:
        return MappingProxyType(dict(self._captures))

    def _active(self) -> None:
        with self._lock:
            if self._stopping or self.closed:
                raise RuntimeError("daemon worker ownership is stopping or closed")

    def start(
        self,
        open_artifact: Callable[[ArtifactRef], AbstractContextManager[BinaryIO]],
        *,
        local_source: LocalSource | None = None,
        wait: bool = False,
        startup_timeout: float = 120,
    ) -> Mapping[int, WorkerProcess]:
        del wait
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("daemon worker creation is already in progress")
        try:
            self._active()
            if self._started:
                raise RuntimeError("daemon workers can only be started once")
            self._started = True
            self._metadata = self._memory.reserve(
                startup_metadata_bytes(len(self._launches)), timeout=0
            )
            self._directory = TemporaryDirectory(
                prefix="remote-workers-", dir=self._parent
            )
            root = Path(self._directory.name)
            first = next(iter(self._launches.values()))
            references: list[ArtifactRef] = [first.startup.bundle, *first.weights]
            references.extend(
                launch.restore.rank.archive
                for launch in self._launches.values()
                if launch.restore is not None
            )
            references.extend(
                launch.initial_weights.rank.archive
                for launch in self._launches.values()
                if launch.initial_weights is not None
            )
            # Deduplicate while preserving order for FileGrants.
            unique_refs: list[ArtifactRef] = list(dict.fromkeys(references))
            if local_source is None:
                self._delivery = FileDelivery(
                    unique_refs, root=root, disk=self._disk, memory=self._memory
                )
            self._grants = FileGrants(root=root, memory=self._memory)
            self._outputs = OutputFiles(root=root, disk=self._disk, memory=self._memory)
            self._active()
            if local_source is not None:
                try:
                    self._grant = self._grants.lend(local_source, unique_refs)
                except OSError as error:
                    if error.errno != errno.EXDEV or self._grants.in_use:
                        raise
                    self._delivery = FileDelivery(
                        unique_refs, root=root, disk=self._disk, memory=self._memory
                    )
            if self._delivery is not None:
                self._delivery.receive(open_artifact)
                self._active()
                self._grant = self._grants.lend(self._delivery, unique_refs)

            for rank, launch in self._launches.items():
                self._active()
                device_id = self._devices[rank]
                worker_rank = launch.startup.logical_by_worker.index(rank)
                req = worker_request(
                    {device_id: (self._prepared[rank].startup, self._host[rank])}
                )
                capture_limits = (
                    self._capture_limits
                    if self._capture_settings is not None
                    and self._capture_settings.includes(rank)
                    else None
                )
                capture_host_bytes = (
                    0 if capture_limits is None else capture_limits.host_bytes
                )
                asgn = f"w-{uuid4().hex[:16]}-r{rank}"
                reserve_port = self._world_size > 1 and worker_rank == 0
                claim_payload: dict[str, Value] = {
                    "devices": dict(req.devices),
                    "host_bytes": req.host_bytes + capture_host_bytes,
                    **({"reserve_rendezvous_port": True} if reserve_port else {}),
                }
                claim_receipt = self._commander.execute(
                    self._node_id, asgn, "claim", claim_payload, timeout=60
                )
                if claim_receipt.error is not None:
                    raise RuntimeError(
                        f"node {self._node_id} refused worker claim for rank {rank}: "
                        f"{claim_receipt.error}"
                    )
                with self._lock:
                    self._assignments[rank] = asgn
                if reserve_port:
                    port = claim_receipt.payload.get("rendezvous_port")
                    if type(port) is not int or not 0 < port < 65536:
                        raise RuntimeError(
                            "rank 0 node daemon failed to supply rendezvous port"
                        )
                    self._rendezvous["master_port"] = port

                capture_upload_bytes = (
                    0
                    if capture_limits is None
                    else capture_limits.disk_bytes + WINDOW_BYTES
                )
                self._exchange.open_assignment(
                    self._node_id,
                    asgn,
                    upload_root=root,
                    prefix_roots={"outputs/": self._outputs.root},
                    max_upload_bytes=max(self._disk.max_bytes, 1 << 30)
                    + capture_upload_bytes,
                    max_upload_files=68,
                )
                relay = self._exchange.open_relay(self._node_id, asgn)
                with self._lock:
                    self._relays[rank] = relay

                # Grant this rank's startup files in NodeExchange.
                rank_startup_refs: list[ArtifactRef] = [
                    launch.startup.bundle,
                    *launch.weights,
                ]
                if launch.restore is not None:
                    rank_startup_refs.append(launch.restore.rank.archive)
                if launch.initial_weights is not None:
                    rank_startup_refs.append(launch.initial_weights.rank.archive)

                startup_keys: set[str] = set()
                startup_files: list[dict[str, Value]] = []
                for idx, ref in enumerate(dict.fromkeys(rank_startup_refs)):
                    key = _grant_key(ref)
                    path = resolve_file(self._grants.root, ref)
                    file_id = f"s{idx}"
                    self._exchange.grant_path(
                        self._node_id,
                        asgn,
                        file_id,
                        path,
                        sha256=ref.sha256,
                        size_bytes=ref.size_bytes,
                    )
                    startup_keys.add(key)
                    startup_files.append(
                        {
                            "file_id": file_id,
                            "key": key,
                            "sha256": ref.sha256,
                            "size_bytes": ref.size_bytes,
                        }
                    )

                remote_capture: RemoteCapture | None = None
                worker_payload: dict[str, Value] = {
                    "rank": worker_rank,
                    "world_size": self._world_size,
                    "device_id": device_id,
                    "master_addr": self._rendezvous["master_addr"],
                    "master_port": self._rendezvous["master_port"],
                    "startup_files": tuple(startup_files),
                    "sequenced_worker_stream": True,
                    "prefetch_group": launch.startup.scope.run_id,
                    "prefetch_bytes": self._prepared[
                        rank
                    ].bindings.max_input_file_bytes,
                    "log_limit_bytes": self._log_limit,
                    "startup_timeout": startup_timeout,
                }
                if capture_limits is not None:
                    assert self._capture_settings is not None
                    scope = self._prepared[rank].startup.scope
                    capture_key = "\0".join(
                        (scope.run_id, scope.worker_incarnation, str(rank))
                    )
                    remote_capture = RemoteCapture(
                        self._capture_settings,
                        capture_limits,
                        artifact_id="profiler."
                        + hashlib.sha256(capture_key.encode()).hexdigest(),
                        disk=self._disk,
                        memory=self._memory,
                    )
                    worker_payload["profiler"] = {
                        "settings": launch.execution.profiler,
                        "disk_bytes": capture_limits.disk_bytes,
                        "max_files": capture_limits.max_files,
                        "finish_seconds": capture_limits.finish_seconds,
                    }
                try:
                    start_receipt = self._commander.execute(
                        self._node_id,
                        asgn,
                        "worker",
                        worker_payload,
                        timeout=max(60.0, float(startup_timeout)),
                    )
                    if start_receipt.error is not None:
                        raise RuntimeError(
                            f"node {self._node_id} failed to start worker rank {rank}: "
                            f"{start_receipt.error}"
                        )
                    if start_receipt.payload.get("input_prefetch") is True:
                        self._prefetch_ranks.add(rank)
                except BaseException:
                    if remote_capture is not None:
                        remote_capture.close()
                    raise
                if remote_capture is not None:
                    with self._lock:
                        self._captures[rank] = remote_capture

                grants_root = self._grants.root
                outputs_root = self._outputs.root

                def make_sync_callback(
                    asgn_id: str = asgn,
                    fixed_keys: set[str] = startup_keys,
                    grants_dir: Path = grants_root,
                    outputs_dir: Path = outputs_root,
                ) -> Callable[[WorkerCall], Mapping[str, Any] | None]:
                    def on_worker_call(call: WorkerCall) -> Mapping[str, Any] | None:
                        call_refs: list[ArtifactRef] = list(call.frames)
                        if call.restore is not None:
                            call_refs.append(call.restore.rank.archive)
                            base = call.restore.info.frozen_base
                            if base is not None and base.artifact is not None:
                                call_refs.append(base.artifact)
                        files_sync: list[dict[str, object]] = []
                        call_idx = 0
                        for ref in dict.fromkeys(call_refs):
                            key = _grant_key(ref)
                            if key in fixed_keys:
                                continue
                            path = resolve_file(grants_dir, ref)
                            fid = f"c{call_idx}"
                            call_idx += 1
                            self._exchange.grant_path(
                                self._node_id,
                                asgn_id,
                                fid,
                                path,
                                sha256=ref.sha256,
                                size_bytes=ref.size_bytes,
                            )
                            files_sync.append(
                                {
                                    "file_id": fid,
                                    "key": key,
                                    "sha256": ref.sha256,
                                    "size_bytes": ref.size_bytes,
                                }
                            )
                        permits_sync = _worker_permits(outputs_dir, call)
                        if not files_sync and not permits_sync:
                            return None
                        return {"files": files_sync, "permits": permits_sync}

                    return on_worker_call

                stream = RelayedStream(
                    relay,
                    registry=self._registry,
                    startup_timeout=startup_timeout,
                    on_worker_call=make_sync_callback(),
                )
                self._streams[rank] = stream
                write_message(cast(BinaryIO, stream), launch)

                def diagnose(assignment: str = asgn) -> str:
                    return _startup_detail(
                        self._exchange.uploads(self._node_id, assignment)
                    )

                remote_child = _RemoteChild(stream)
                self._processes[rank] = WorkerProcess(
                    cast(ConnectedProcess, remote_child),
                    WorkerStartupConnection(
                        launch.startup,
                        cast(BinaryIO, stream),
                        cast(BinaryIO, stream),
                        node=self._node_id,
                        diagnose=diagnose,
                    ),
                )

            self._active()
            self._files = NodeFiles(
                self._parent,
                self._disk,
                self._memory,
                self._grants,
                self._outputs,
                prefetch=self._prefetch_inputs if self._prefetch_ranks else None,
            )
            self.launched = True
            return MappingProxyType(dict(self._processes))
        finally:
            self._busy.release()

    def _prefetch_inputs(self, frames: Mapping[int, list[SpooledFrame]]) -> None:
        """Wait for node-local copies while the preceding invocation owns the GPUs."""
        with self._lock:
            if self._stopping or self.closed:
                return
            assignments = {
                rank: self._assignments[rank]
                for rank in frames
                if rank in self._prefetch_ranks
            }
        if not assignments:
            return
        try:
            with ExitStack() as grants:
                workers: dict[str, Value] = {}
                for rank, assignment in assignments.items():
                    files: list[Value] = []
                    for frame in frames[rank]:
                        ref = frame.reference
                        grant = self._exchange.grant_path(
                            self._node_id,
                            assignment,
                            "p" + ref.id,
                            frame.path,
                            sha256=ref.sha256,
                            size_bytes=ref.size_bytes,
                        )
                        grants.callback(
                            self._exchange.revoke_file, self._node_id, assignment, grant
                        )
                        files.append(
                            {
                                "file_id": grant.file_id,
                                "key": _grant_key(ref),
                                "sha256": ref.sha256,
                                "size_bytes": ref.size_bytes,
                            }
                        )
                    workers[assignment] = tuple(files)
                receipt = self._commander.execute(
                    self._node_id,
                    next(iter(assignments.values())),
                    "prefetch",
                    {"workers": workers},
                )
                if receipt.error is not None:
                    raise RuntimeError(receipt.error)
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            # Dispatch still delivers and verifies every input before release.
            logging.getLogger(__name__).info(
                "Input prefetch on %s missed: %s", self._node_id, error
            )

    def stop(self) -> None:
        """Close all relay channels and stop remote assignments on the daemon."""
        with self._lock:
            self._stopping = True
            if self._delivery is not None:
                self._delivery.cancel()
            relays = list(self._relays.values())
            assignments = list(self._assignments.items())
            self._assignments.clear()
            self._relays.clear()
        # Close relays first so any blocked stream_down / read_up wakes immediately.
        for relay in relays:
            relay.close()
        for rank, asgn in assignments:
            capture = self._captures.get(rank)
            stop_timeout = (
                30.0
                if capture is None
                else max(30.0, capture.limits.finish_seconds + 120.0)
            )
            receipt_payload: Mapping[str, Value] | None = None
            with suppress(Exception):
                receipt = self._commander.execute(
                    self._node_id, asgn, "stop", {}, timeout=stop_timeout
                )
                if receipt.error is None:
                    receipt_payload = receipt.payload
            uploaded = self._exchange.uploads(self._node_id, asgn)
            if capture is not None:
                capture.finalize(receipt_payload, uploaded)
            self._exchange.close_assignment(self._node_id, asgn)
        if self._busy.locked():
            raise RuntimeError("daemon worker creation has not finished cleanup")

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.stop()
            for stream in self._streams.values():
                with suppress(Exception):
                    stream.close()
            self._streams.clear()
            errors: list[BaseException] = []
            for capture in self._captures.values():
                try:
                    capture.close()
                except BaseException as error:
                    errors.append(error)
            self._captures.clear()
            for owner in (
                self._grant,
                self._delivery,
                self._outputs,
                self._grants,
            ):
                if owner is not None:
                    try:
                        owner.close()
                    except BaseException as error:
                        errors.append(error)
            if errors:
                raise BaseExceptionGroup(
                    "daemon worker files still require cleanup", errors
                )
            if self._directory is not None:
                self._directory.cleanup()
            if self._metadata is not None:
                self._metadata.close()
            self.closed = True

    def __enter__(self) -> Self:
        self._active()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
