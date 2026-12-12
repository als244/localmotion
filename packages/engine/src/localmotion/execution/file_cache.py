"""Read-only checkpoint extents and a bounded, kernel-visible row cache."""

from __future__ import annotations

import mmap
import os
import tempfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from localmotion.checkpoint.file_ranges import FileRange

type Indices = np.ndarray[tuple[int], np.dtype[np.int64]]


class _Extent(NamedTuple):
    start: int
    end: int
    mapping: mmap.mmap
    offset: int

    def bytes_view(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]]:
        return np.frombuffer(
            self.mapping,
            dtype=np.uint8,
            count=self.end - self.start,
            offset=self.offset,
        )


def _extent(fd: int, start: int, offset: int, size: int) -> _Extent:
    if offset < 0 or size <= 0 or offset + size > os.fstat(fd).st_size:
        raise ValueError("SSD tensor range is outside its source file")
    delta = offset % mmap.ALLOCATIONGRANULARITY
    mapping = mmap.mmap(
        fd, size + delta, access=mmap.ACCESS_READ, offset=offset - delta
    )
    # File pages are ordinary reclaimable OS pages. Only the spill lease is
    # registered with CUDA. Avoid speculative reads of unrelated table rows.
    mapping.madvise(mmap.MADV_RANDOM)
    return _Extent(start, start + size, mapping, delta)


class FileRowCache:
    """A single executor lease shared by all calls using this frozen table."""

    def __init__(self, host: torch.Tensor, shape: tuple[int, int], dtype: torch.dtype):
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
        self._extents: list[_Extent] = []
        self._keys = np.empty(0, dtype=np.int64)
        self._slots = np.empty(0, dtype=np.int64)
        self._pending: torch.cuda.Event | None = None

    def bind(self, spans: Iterable[FileRange]) -> None:
        """Open checkpoint ranges in tensor order without faulting their data in."""
        parts = []
        start = 0
        for path, offset, size in spans:
            if size % self.row_bytes:
                raise ValueError("SSD checkpoint extents must contain complete rows")
            with path.open("rb") as stream:
                parts.append(_extent(stream.fileno(), start, offset, size))
            start += size
        if start != self.nbytes:
            raise ValueError("SSD checkpoint ranges do not cover the logical table")
        self._reset(parts)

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
            self._reset([_extent(stream.fileno(), 0, 0, self.nbytes)])

    def _reset(self, parts: list[_Extent]) -> None:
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
            target = data.view(torch.uint8).numpy()
            pos = start * dtype.itemsize
            while target.size:
                part = self._extents[index]
                size = min(target.size, part.end - pos)
                target[:size] = part.bytes_view()[
                    pos - part.start : pos - part.start + size
                ]
                part.mapping.madvise(mmap.MADV_DONTNEED)
                pos += size
                target = target[size:]
                if pos == part.end:
                    index += 1
            yield start, data

    def _load(self, rows: Indices, slots: Indices) -> None:
        """Read sorted misses once, releasing file mappings' resident pages."""
        # A single thread would serialize the SSD page faults. Split sorted
        # misses into disjoint destinations, even for a single checkpoint file.
        tile = min(2048, max(64, len(rows) // 32))
        jobs = []
        start = 0
        for part in self._extents:
            end = int(np.searchsorted(rows, part.end // self.row_bytes))
            for i in range(start, end, tile):
                jobs.append((part, i, min(end, i + tile)))
            start = end
            if end == len(rows):
                break

        def read(job: tuple[_Extent, int, int]) -> None:
            part, i, j = job
            indices = rows[i:j] - part.start // self.row_bytes
            source = part.bytes_view().reshape(-1, self.row_bytes)
            self._data[slots[i:j]] = source[indices]
            # Release the touched file pages as each job completes. Only the
            # copied rows in the spill pool need to remain resident.
            offset = part.offset + int(indices[0]) * self.row_bytes
            offset -= offset % mmap.PAGESIZE
            stop = part.offset + (int(indices[-1]) + 1) * self.row_bytes
            part.mapping.madvise(mmap.MADV_DONTNEED, offset, stop - offset)

        if len(rows) < 128 or len(jobs) == 1:
            for job in jobs:
                read(job)
        else:
            with ThreadPoolExecutor(max_workers=32) as pool:
                for _ in pool.map(read, jobs):
                    pass

    def resolve(self, request: Indices) -> None:
        """Map duplicates to one slot, protecting all current hits from eviction."""
        if not self._extents:
            raise RuntimeError("uninitialized SSD parameter")
        if request.size > self.capacity:
            raise ValueError("lookup window exceeds SSD cache capacity")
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
            self._load(missing, chosen)
            slots[~hits] = chosen
            keys = np.concatenate((missing, self._keys[keep]))
            order = keys.argsort()
            self._keys = keys[order]
            self._slots = np.concatenate((chosen, self._slots[keep]))[order]
        self._indices[: request.size] = slots[inverse]

    def prepare(self, tokens: torch.Tensor) -> None:
        # Only IDs travel from GPU to CPU. A different stream may have
        # consumed this same cache during an earlier call.
        if self._pending is not None:
            torch.cuda.current_stream(tokens.device).wait_event(self._pending)
        request = self._scratch.view(tokens.dtype)[: tokens.numel()]
        # Blocking D2H into the existing pinned index buffer orders the CPU
        # refill after the preceding GPU read. resolve replaces IDs with slots.
        request.copy_(tokens)
        self.resolve(request.numpy())

    def record_read(self) -> None:
        if self._pending is None:
            self._pending = torch.cuda.Event()  # type: ignore[no-untyped-call]
        self._pending.record()
