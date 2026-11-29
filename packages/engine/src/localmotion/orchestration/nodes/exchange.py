"""Assignment-scoped bounded file exchange between the service and node daemons."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import BinaryIO

from localmotion_client._records import integer
from localmotion_client.protocol.requests import identifier

CHUNK_BYTES = 64 << 10
ALLOWED_UPLOAD_PREFIXES = (
    "programs/",
    "profiled/",
    "calibrated/",
    "communication/",
    "failures/",
    "logs/",
    "outputs/",
    "traces/",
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
    max_upload_bytes: int = 0
    max_upload_files: int = 0
    uploaded_bytes: int = 0
    uploaded: dict[str, UploadedFile] = field(default_factory=dict)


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
        max_upload_bytes: int = 0,
        max_upload_files: int = 0,
    ) -> None:
        identifier(node_id, "node ID")
        identifier(assignment, "assignment")
        integer(max_upload_bytes, "max upload bytes")
        integer(max_upload_files, "max upload files")
        with self._lock:
            key = (node_id, assignment)
            bucket = self._buckets.get(key)
            if bucket is None:
                self._buckets[key] = _AssignmentBucket(
                    node_id=node_id,
                    assignment=assignment,
                    upload_root=None if upload_root is None else upload_root.resolve(),
                    max_upload_bytes=max_upload_bytes,
                    max_upload_files=max_upload_files,
                )
            else:
                if upload_root is not None:
                    bucket.upload_root = upload_root.resolve()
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
        with self._lock:
            bucket = self._buckets.get((node_id, assignment))
            if bucket is None or bucket.upload_root is None:
                raise KeyError("assignment upload target is unavailable")
            if (
                slot_id not in bucket.uploaded
                and len(bucket.uploaded) >= bucket.max_upload_files
            ):
                raise ValueError("assignment upload file count exceeds envelope")
            if bucket.uploaded_bytes + content_length > bucket.max_upload_bytes:
                raise ValueError("assignment upload bytes exceed envelope")
            final = (bucket.upload_root / parsed.as_posix()).resolve()
            if not final.is_relative_to(bucket.upload_root):
                raise ValueError("upload target escaped assignment root")
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp = final.parent / f".upload-{slot_id}.tmp"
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

    def close_assignment(self, node_id: str, assignment: str) -> None:
        with self._lock:
            self._buckets.pop((node_id, assignment), None)

    def close(self) -> None:
        with self._lock:
            self._buckets.clear()
