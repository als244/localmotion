"""Assignment-scoped bounded file exchange between the service and node daemons."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import Condition, Lock, RLock
from time import monotonic
from typing import BinaryIO

from localmotion_client._records import integer
from localmotion_client.protocol.requests import identifier

CHUNK_BYTES = 64 << 10
RELAY_BUFFER_BYTES = 16 << 20
RELAY_DOWN_CHUNK_BYTES = 1 << 20
RELAY_SYNC_BIT = 1 << 30
ALLOWED_UPLOAD_PREFIXES = (
    "programs/",
    "measured/",
    "calibrated/",
    "communication/",
    "failures/",
    "logs/",
    "outputs/",
    "traces/",
    "captures/",
    "checkpoints/",
)


def _safe_relpath(relpath: str) -> PurePosixPath:
    if not isinstance(relpath, str) or not relpath or len(relpath) > 512:
        raise ValueError("invalid assignment relative path")
    if "\0" in relpath or "\\" in relpath or relpath.startswith("/"):
        raise ValueError("assignment relative path must be normalized POSIX")
    parsed = PurePosixPath(relpath)
    if parsed.is_absolute() or any(part in ("", ".", "..") for part in parsed.parts):
        raise ValueError("assignment relative path cannot escape root")
    normalized = parsed.as_posix()
    if not any(normalized.startswith(prefix) for prefix in ALLOWED_UPLOAD_PREFIXES):
        raise ValueError("assignment upload path is outside allowed directories")
    return parsed


def file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


@dataclass(frozen=True)
class GrantedFile:
    file_id: str
    size_bytes: int
    sha256: str
    open_stream: Callable[[], AbstractContextManager[BinaryIO]]


@dataclass(frozen=True)
class UploadedFile:
    slot_id: str
    relpath: str
    path: Path
    size_bytes: int
    sha256: str


@dataclass
class _AssignmentBucket:
    node_id: str
    assignment: str
    grants: dict[str, GrantedFile] = field(default_factory=dict)
    upload_root: Path | None = None
    prefix_roots: dict[str, Path] = field(default_factory=dict)
    max_upload_bytes: int = 0
    max_upload_files: int = 0
    uploaded_bytes: int = 0
    uploaded: dict[str, UploadedFile] = field(default_factory=dict)
    relay: RelayChannel | None = None


class RelayChannel:
    """Bounded bidirectional byte relay between service RelayedStream and NodeDaemon."""

    def __init__(self, *, max_buffer_bytes: int = RELAY_BUFFER_BYTES) -> None:
        self._max_bytes = integer(max_buffer_bytes, "relay buffer bytes", minimum=65536)
        self._cond = Condition()
        self._down: deque[bytes] = deque()
        self._down_bytes = 0
        self._up: deque[bytes] = deque()
        self._up_bytes = 0
        self._closed_down = False
        self._closed_up = False
        self._fenced = False
        # A retry can arrive while the original HTTP handler is still waiting.
        self._down_request = Lock()
        self._down_sequence = 0
        self._down_reply = (b"", False)
        self._up_request = Lock()
        self._up_sequence = 0
        self._up_fingerprint: tuple[bytes, bool] | None = None

    def write_down(self, data: bytes, *, timeout: float = 300) -> None:
        if not data:
            return
        deadline = monotonic() + timeout
        with self._cond:
            while (
                not self._closed_down
                and not self._fenced
                and self._down_bytes >= self._max_bytes
            ):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("relay downlink buffer full")
                self._cond.wait(remaining)
            if self._closed_down or self._fenced:
                raise BrokenPipeError("relay downlink is closed")
            self._down.append(data)
            self._down_bytes += len(data)
            self._cond.notify_all()

    def poll_down(
        self,
        *,
        sequence: int | None = None,
        max_bytes: int = RELAY_DOWN_CHUNK_BYTES,
        timeout: float = 10.0,
    ) -> tuple[bytes, bool]:
        """The next poll acknowledges the previous chunk, including an empty poll."""
        if sequence is None:
            return self._poll_down(max_bytes, timeout)
        with self._down_request:
            with self._cond:
                if self._fenced:
                    return b"", True
                if sequence == self._down_sequence and sequence > 0:
                    return self._down_reply
                if sequence != self._down_sequence + 1:
                    raise ValueError("out-of-order worker downlink poll")
            reply = self._poll_down(max_bytes, timeout)
            self._down_sequence, self._down_reply = sequence, reply
            return reply

    def _poll_down(self, max_bytes: int, timeout: float) -> tuple[bytes, bool]:
        deadline = monotonic() + timeout
        with self._cond:
            while not self._down and not self._closed_down and not self._fenced:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return b"", False
                self._cond.wait(remaining)
            if self._fenced or not self._down:
                return b"", True
            out = bytearray()
            while self._down and len(out) < max_bytes:
                head = self._down[0]
                take = max_bytes - len(out)
                if len(head) <= take:
                    out.extend(self._down.popleft())
                    self._down_bytes -= len(head)
                else:
                    out.extend(head[:take])
                    self._down[0] = head[take:]
                    self._down_bytes -= take
            self._cond.notify_all()
            eof = not self._down and (self._closed_down or self._fenced)
            return bytes(out), eof

    def push_up(
        self,
        data: bytes,
        *,
        sequence: int | None = None,
        eof: bool = False,
        timeout: float = 300,
    ) -> None:
        """Append each sequenced chunk once, even if its acknowledgment is lost."""
        if sequence is None:
            self._push_up(data, eof, timeout)
            return
        fingerprint = hashlib.sha256(data).digest(), eof
        with self._up_request:
            with self._cond:
                if self._fenced:
                    # The controller can close after consuming the final reply
                    # but before the daemon sends (or retries) its empty EOF.
                    # Acknowledge only that marker, without reopening the relay.
                    last = self._up_fingerprint
                    retry = sequence == self._up_sequence and last == fingerprint
                    ended = last is not None and last[1]
                    next_eof = not ended and sequence == self._up_sequence + 1
                    if eof and not data and (retry or next_eof):
                        return
                    raise BrokenPipeError("relay uplink is closed")
                if sequence == self._up_sequence and sequence > 0:
                    if fingerprint != self._up_fingerprint:
                        raise ValueError("worker uplink replay changed its contents")
                    return
                if sequence != self._up_sequence + 1 or self._closed_up:
                    raise ValueError("out-of-order worker uplink chunk")
            self._push_up(data, eof, timeout)
            self._up_sequence, self._up_fingerprint = sequence, fingerprint

    def _push_up(self, data: bytes, eof: bool, timeout: float) -> None:
        deadline = monotonic() + timeout
        with self._cond:
            if data:
                while (
                    not self._closed_up
                    and not self._fenced
                    and self._up_bytes >= self._max_bytes
                ):
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("relay uplink buffer full")
                    self._cond.wait(remaining)
                if self._closed_up or self._fenced:
                    raise BrokenPipeError("relay uplink is closed")
                self._up.append(data)
                self._up_bytes += len(data)
            if eof:
                self._closed_up = True
            self._cond.notify_all()

    def read_up(self, size: int, *, timeout: float | None = None) -> bytes:
        deadline = None if timeout is None else monotonic() + timeout
        with self._cond:
            while not self._up and not self._closed_up and not self._fenced:
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("relay uplink read timed out")
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(1.0)
            if not self._up:
                return b""
            head = self._up[0]
            if size < 0 or len(head) <= size:
                chunk = self._up.popleft()
                self._up_bytes -= len(chunk)
            else:
                chunk = head[:size]
                self._up[0] = head[size:]
                self._up_bytes -= size
            self._cond.notify_all()
            return chunk

    def close_down(self) -> None:
        with self._cond:
            self._closed_down = True
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed_down = True
            self._closed_up = True
            self._fenced = True
            self._cond.notify_all()


class NodeExchange:
    """Bounded per-assignment file grant and upload registry on the service."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._buckets: dict[tuple[str, str], _AssignmentBucket] = {}

    def open_assignment(
        self,
        node_id: str,
        assignment: str,
        *,
        upload_root: Path | None = None,
        prefix_roots: Mapping[str, Path] | None = None,
        max_upload_bytes: int = 0,
        max_upload_files: int = 0,
    ) -> None:
        identifier(node_id, "node ID")
        identifier(assignment, "assignment")
        integer(max_upload_bytes, "max upload bytes")
        integer(max_upload_files, "max upload files")
        resolved_prefixes = (
            {prefix: root.resolve() for prefix, root in prefix_roots.items()}
            if prefix_roots is not None
            else {}
        )
        with self._lock:
            key = (node_id, assignment)
            bucket = self._buckets.get(key)
            if bucket is None:
                self._buckets[key] = _AssignmentBucket(
                    node_id=node_id,
                    assignment=assignment,
                    upload_root=None if upload_root is None else upload_root.resolve(),
                    prefix_roots=resolved_prefixes,
                    max_upload_bytes=max_upload_bytes,
                    max_upload_files=max_upload_files,
                )
            else:
                if upload_root is not None:
                    bucket.upload_root = upload_root.resolve()
                bucket.prefix_roots.update(resolved_prefixes)
                bucket.max_upload_bytes = max(bucket.max_upload_bytes, max_upload_bytes)
                bucket.max_upload_files = max(bucket.max_upload_files, max_upload_files)

    def grant_path(
        self,
        node_id: str,
        assignment: str,
        file_id: str,
        path: Path,
        *,
        sha256: str | None = None,
        size_bytes: int | None = None,
    ) -> GrantedFile:
        identifier(file_id, "file ID")
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if sha256 is None or size_bytes is None:
            computed_sha, computed_size = file_sha256(resolved)
            sha256 = computed_sha if sha256 is None else sha256
            size_bytes = computed_size if size_bytes is None else size_bytes
        entry = GrantedFile(
            file_id=file_id,
            size_bytes=size_bytes,
            sha256=sha256,
            open_stream=lambda p=resolved: p.open("rb"),  # type: ignore[misc]
        )
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None:
                raise KeyError("assignment exchange is not open")
            bucket.grants[file_id] = entry
        return entry

    def revoke_file(self, node_id: str, assignment: str, grant: GrantedFile) -> None:
        """End a transient download without touching a subsequently replaced grant."""
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is not None and bucket.grants.get(grant.file_id) is grant:
                del bucket.grants[grant.file_id]

    def grant_stream(
        self,
        node_id: str,
        assignment: str,
        file_id: str,
        *,
        size_bytes: int,
        sha256: str,
        open_stream: Callable[[], AbstractContextManager[BinaryIO]],
    ) -> GrantedFile:
        identifier(file_id, "file ID")
        integer(size_bytes, "granted file size")
        entry = GrantedFile(
            file_id=file_id,
            size_bytes=size_bytes,
            sha256=sha256,
            open_stream=open_stream,
        )
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None:
                raise KeyError("assignment exchange is not open")
            bucket.grants[file_id] = entry
        return entry

    def get_grant(self, node_id: str, assignment: str, file_id: str) -> GrantedFile:
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None or file_id not in bucket.grants:
                raise KeyError("granted file is unavailable")
            return bucket.grants[file_id]

    def prepare_upload(
        self,
        node_id: str,
        assignment: str,
        slot_id: str,
        *,
        relpath: str,
        content_length: int,
    ) -> tuple[Path, Path]:
        """Validate upload bounds and return ``(tmp_path, final_path)``."""
        identifier(slot_id, "upload slot")
        integer(content_length, "upload length")
        parsed = _safe_relpath(relpath)
        normalized = parsed.as_posix()
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None:
                raise KeyError("assignment upload target is unavailable")
            target_root = bucket.upload_root
            subpath = normalized
            for prefix, mapped in bucket.prefix_roots.items():
                if normalized.startswith(prefix):
                    target_root = mapped
                    subpath = normalized[len(prefix) :]
                    break
            if target_root is None or not subpath:
                raise KeyError("assignment upload target is unavailable")
            previous = bucket.uploaded.get(slot_id)
            if previous is None and len(bucket.uploaded) >= bucket.max_upload_files:
                raise ValueError("assignment upload file count exceeds envelope")
            projected_bytes = (
                bucket.uploaded_bytes
                - (0 if previous is None else previous.size_bytes)
                + content_length
            )
            if projected_bytes > bucket.max_upload_bytes:
                raise ValueError("assignment upload bytes exceed envelope")
            final = (target_root / subpath).resolve()
            if not final.is_relative_to(target_root):
                raise ValueError("upload target escaped assignment root")
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp = final.parent / f".upload-{assignment}-{slot_id}.tmp"
            return tmp, final

    def record_upload(
        self,
        node_id: str,
        assignment: str,
        slot_id: str,
        *,
        relpath: str,
        path: Path,
        size_bytes: int,
        sha256: str,
    ) -> UploadedFile:
        parsed = _safe_relpath(relpath)
        record = UploadedFile(
            slot_id=slot_id,
            relpath=parsed.as_posix(),
            path=path,
            size_bytes=size_bytes,
            sha256=sha256,
        )
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None:
                raise KeyError("assignment upload target is closed")
            previous = bucket.uploaded.get(slot_id)
            if previous is not None:
                bucket.uploaded_bytes -= previous.size_bytes
            bucket.uploaded[slot_id] = record
            bucket.uploaded_bytes += size_bytes
        return record

    def uploads(self, node_id: str, assignment: str) -> dict[str, UploadedFile]:
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            return {} if bucket is None else dict(bucket.uploaded)

    def open_relay(
        self,
        node_id: str,
        assignment: str,
        *,
        max_buffer_bytes: int = RELAY_BUFFER_BYTES,
    ) -> RelayChannel:
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None:
                raise KeyError("assignment exchange is not open")
            if bucket.relay is None:
                bucket.relay = RelayChannel(max_buffer_bytes=max_buffer_bytes)
            return bucket.relay

    def get_relay(self, node_id: str, assignment: str) -> RelayChannel:
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None or bucket.relay is None:
                raise KeyError("assignment relay channel is unavailable")
            return bucket.relay

    def fence_node(self, node_id: str) -> None:
        """Close all relay channels owned by a fenced or departing node."""
        with self._lock:
            for (nid, _), bucket in self._buckets.items():
                if nid == node_id and bucket.relay is not None:
                    bucket.relay.close()

    def close_assignment(self, node_id: str, assignment: str) -> None:
        with self._lock:
            bucket = self._buckets.pop((node_id, assignment), None)
            if bucket is not None and bucket.relay is not None:
                bucket.relay.close()

    def close(self) -> None:
        with self._lock:
            for bucket in self._buckets.values():
                if bucket.relay is not None:
                    bucket.relay.close()
            self._buckets.clear()
