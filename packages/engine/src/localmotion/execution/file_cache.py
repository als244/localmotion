"""Read-only checkpoint extents and a bounded, kernel-visible row cache."""

from __future__ import annotations

import ctypes
import errno
import os
import tempfile
import weakref
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from functools import cache
from threading import Event
from typing import Any, NamedTuple

import numpy as np
import torch

from localmotion.checkpoint.file_ranges import FileRange, read_into
from localmotion.libraries import resolve_library

type Indices = np.ndarray[tuple[int], np.dtype[np.int64]]


class _Source:
    """Keep one read descriptor per checkpoint file across worker calls."""

    def __init__(self, fd: int):
        self.fd = fd
        weakref.finalize(self, os.close, fd)
        self.size = os.fstat(fd).st_size
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)


class _Extent(NamedTuple):
    start: int
    end: int
    source: _Source
    offset: int


@cache
def _reader() -> Any:
    path = resolve_library("liblocalmotion_ssd.so")
    if path is None:
        raise RuntimeError("file-backed lookups require the LocalMotion SSD library")
    library = ctypes.CDLL(str(path))
    try:
        read = library.localmotion_ssd_read_rows
    except AttributeError as exc:
        raise RuntimeError(
            "rebuild the LocalMotion SSD library to enable file-backed lookups"
        ) from exc
    size = ctypes.c_uint64
    pointer = ctypes.c_void_p
    read.argtypes = [
        ctypes.c_int,
        size,
        size,
        size,
        size,
        size,
        pointer,
        size,
        pointer,
        pointer,
    ]
    read.restype = ctypes.c_int
    return read


@cache
def _pool() -> ThreadPoolExecutor:
    # Share threads across lookup windows and tables in the same worker.
    return ThreadPoolExecutor(max_workers=32, thread_name_prefix="ssd-rows")


class FileRowCache:
    """A single executor lease shared by all calls using this frozen table."""

    def __init__(
        self,
        host: torch.Tensor,
        shape: tuple[int, int],
        dtype: torch.dtype,
        *,
        double_buffer: bool = False,
    ):
        if (
            host.device.type != "cpu"
            or host.dtype != torch.uint8
            or host.ndim != 1
            or not host.is_contiguous()
        ):
            raise ValueError("the SSD cache requires contiguous host bytes")
        self.peer: FileRowCache | None = None
        self.offset_bytes = 0
        self._second = False
        self._ready: Event | None = None
        if double_buffer:
            if host.numel() % 2:
                raise ValueError("unequal SSD row buffers")
            host, spare = host.chunk(2)
            self.peer = FileRowCache(spare, shape, dtype)
            self.peer.offset_bytes = host.numel()
        self.rows, width = shape
        self.row_bytes = width * dtype.itemsize
        self.nbytes = self.rows * self.row_bytes
        capacity = host.numel() // (self.row_bytes + 8)
        if (
            not (1 <= capacity <= self.rows)
            or ((capacity * self.row_bytes + 7) // 8 + capacity) * 8 != host.numel()
        ):
            raise ValueError("invalid mapped row cache geometry")
        self.capacity = capacity
        self._data = host[: capacity * self.row_bytes].numpy().reshape(capacity, -1)
        self._scratch = host[-8 * capacity :]
        self._indices = self._scratch.view(torch.int64).numpy()
        self._last: tuple[Indices, Indices] | None = None
        self._reset([])
        self._pending: torch.cuda.Event | None = None

    def inactive(self) -> FileRowCache:
        assert self.peer is not None
        return self if self._second else self.peer

    def activate(self, ready: Event) -> None:
        """Rotate only between synchronized calls. Wait at first use."""
        assert self.peer is not None
        self._second = not self._second
        self._ready = ready

    def current(self) -> FileRowCache:
        if self._ready is not None:
            self._ready.wait()
            self._ready = None
        if self._second:
            assert self.peer is not None
            return self.peer
        return self

    def _bind(self, parts: list[_Extent]) -> None:
        self._reset(parts)
        if self.peer is not None:
            self.peer._reset(parts)

    def bind(self, spans: Iterable[FileRange]) -> None:
        """Open checkpoint ranges in tensor order without faulting their data in."""
        parts = []
        sources = {}
        start = 0
        for path, offset, size in spans:
            if size % self.row_bytes:
                raise ValueError("SSD checkpoint extents must contain complete rows")
            if path not in sources:
                sources[path] = _Source(os.open(path, os.O_RDONLY))
            source = sources[path]
            if offset < 0 or size <= 0 or offset + size > source.size:
                raise ValueError("SSD tensor range is outside its source file")
            parts.append(_Extent(start, start + size, source, offset))
            start += size
        if start != self.nbytes:
            raise ValueError("SSD checkpoint ranges do not cover the logical table")
        self._bind(parts)

    def initialize(
        self,
        dtype: torch.dtype,
        chunk_bytes: int,
    ) -> Iterator[tuple[int, torch.Tensor]]:
        """Stream non-verbatim initializers and restores into a private file."""
        with tempfile.TemporaryFile() as stream:
            for start, tensor in self._chunks(dtype, chunk_bytes):
                yield start, tensor
                stream.write(memoryview(tensor.view(torch.uint8).numpy()))
            stream.flush()
            source = _Source(os.dup(stream.fileno()))
            self._bind([_Extent(0, self.nbytes, source, 0)])

    def _reset(self, parts: list[_Extent]) -> None:
        self._last = None
        self._extents = parts
        self._keys = np.empty(0, dtype=np.int64)
        self._slots = np.empty(0, dtype=np.int64)

    def _chunks(
        self, dtype: torch.dtype, chunk_bytes: int
    ) -> Iterator[tuple[int, torch.Tensor]]:
        count = self.nbytes // dtype.itemsize
        size = min(chunk_bytes // dtype.itemsize, count)
        if not size:
            raise ValueError("chunk_bytes must hold at least one tensor element")
        buffer = torch.empty(size, dtype=dtype, device="cpu")
        for start in range(0, count, size):
            yield start, buffer[: count - start]

    def export(
        self, dtype: torch.dtype, chunk_bytes: int
    ) -> Iterator[tuple[int, torch.Tensor]]:
        """Stream the logical table even if most rows have never been requested."""
        if not self._extents:
            raise RuntimeError("uninitialized SSD parameter")
        index = 0
        for start, data in self._chunks(dtype, chunk_bytes):
            target = memoryview(data.view(torch.uint8).numpy())
            pos = start * dtype.itemsize
            while target:
                part = self._extents[index]
                size = min(len(target), part.end - pos)
                read_into(
                    part.source.fd, part.offset + pos - part.start, [target[:size]]
                )
                pos += size
                target = target[size:]
                if pos == part.end:
                    index += 1
            yield start, data

    def _load(self, rows: Indices, slots: Indices) -> None:
        """Read just the missing bytes straight into disjoint pinned slots."""
        fetch = _reader()
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        slots = np.ascontiguousarray(slots, dtype=np.int64)
        data = self._data.ctypes.data
        ids, targets = rows.ctypes.data, slots.ctypes.data
        jobs = []
        start = 0
        width = self.row_bytes
        tile = min(2048, max(64, len(rows) // 32))
        for part in self._extents:
            end = int(np.searchsorted(rows, part.end // width))
            for i in range(start, end, tile):
                jobs.append((part, i, min(tile, end - i)))
            start = end
            if end == len(rows):
                break

        def read(job: tuple[_Extent, int, int]) -> None:
            part, i, count = job
            code = fetch(
                part.source.fd,
                part.offset,
                part.start // width,
                (part.end - part.start) // width,
                width,
                self.capacity,
                data,
                count,
                ids + i * rows.itemsize,
                targets + i * slots.itemsize,
            )
            if code == errno.ENODATA:
                raise EOFError("checkpoint ended before the declared tensor range")
            if code:
                raise OSError(code, os.strerror(code))

        if len(rows) < 128 or len(jobs) == 1:
            for job in jobs:
                read(job)
        else:
            pending = []
            try:
                pool = _pool()
                for job in jobs:
                    pending.append(pool.submit(read, job))
            finally:
                # Even on an error all readers must finish before spill slots
                # can be reused or the worker can release the pinned lease.
                wait(pending)
            for future in pending:
                future.result()

    def resolve(self, request: Indices) -> None:
        """Map duplicates to one slot, protecting all current hits from eviction."""
        if not self._extents:
            raise RuntimeError("uninitialized SSD parameter")
        if request.ndim != 1 or request.dtype not in (np.int32, np.int64):
            raise ValueError("SSD row IDs must be an int32 or int64 vector")
        if request.size > self.capacity:
            raise ValueError("lookup window exceeds SSD cache capacity")
        # A repeated lookup (e.g. backward recomputation) needs no sorting
        # or file I/O. Compare exact IDs before restoring the pinned slots.
        if self._last is not None and np.array_equal(request, self._last[0]):
            self._indices[: request.size] = self._last[1]
            return
        self._last = None
        rows, inverse = np.unique(request, return_inverse=True)
        if rows.size and (rows[0] < 0 or rows[-1] >= self.rows):
            raise IndexError("SSD embedding row out of range")
        positions = np.searchsorted(self._keys, rows)
        hits = positions < self._keys.size
        hits[hits] = self._keys[positions[hits]] == rows[hits]
        slots = np.empty_like(rows)
        slots[hits] = self._slots[positions[hits]]
        if not hits.all():
            # Use empty slots first. Evict only entries outside this request.
            missing = rows[~hits]
            used = len(self._keys)
            chosen = np.arange(
                used, min(self.capacity, used + len(missing)), dtype=np.int64
            )
            keep = np.ones(used, dtype=np.bool_)
            if len(chosen) < len(missing):
                available = np.ones(used, dtype=np.bool_)
                available[positions[hits]] = False
                evict = np.flatnonzero(available)[: len(missing) - len(chosen)]
                keep[evict] = False
                chosen = np.concatenate((chosen, self._slots[evict]))
            try:
                self._load(missing, chosen)
            except BaseException:
                # Evictions can overwrite a subset of old entries before
                # another read fails. Never reuse their stale mappings.
                self._reset(self._extents)
                raise
            slots[~hits] = chosen
            keys = np.concatenate((missing, self._keys[keep]))
            order = keys.argsort()
            self._keys = keys[order]
            self._slots = np.concatenate((chosen, self._slots[keep]))[order]
        # The request can alias the pinned scratch that we overwrite below.
        resolved = slots[inverse]
        self._last = (request.copy(), resolved)
        self._indices[: request.size] = resolved

    def prepare(self, tokens: torch.Tensor) -> None:
        # Only IDs travel from GPU to CPU. A different stream may have
        # consumed this same cache during an earlier call.
        if self._pending is not None:
            torch.cuda.current_stream(tokens.device).wait_event(self._pending)
        request = self._scratch.view(tokens.dtype)[: tokens.numel()]
        # The blocking ID copy into pinned scratch waits for the preceding GPU
        # read to finish before resolve replaces the IDs with slot indices.
        request.copy_(tokens)
        self.resolve(request.numpy())

    def record_read(self) -> None:
        if self._pending is None:
            self._pending = torch.cuda.Event()  # type: ignore[no-untyped-call]
        self._pending.record()
