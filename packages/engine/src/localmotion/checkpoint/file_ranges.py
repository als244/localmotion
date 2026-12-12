"""Bounded, file-ordered reads into the storage this worker owns."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch

    from localmotion.artifacts.tensors import TensorChunk
    from localmotion.execution.spill import SpillStorage


class FileRange(NamedTuple):
    """Bytes to copy verbatim from a worker-local file into a tensor."""

    path: Path
    offset: int
    nbytes: int


type CheckpointRanges = Callable[["TensorChunk", int], Iterable[FileRange] | None]


class FileTensorInitializer(NamedTuple):
    """A normal tensor filler with optional file ranges in destination order."""

    fill: Callable[[TensorChunk, torch.Tensor], None]
    checkpoint_ranges: CheckpointRanges

    def __call__(self, request: TensorChunk, destination: torch.Tensor) -> None:
        self.fill(request, destination)


class _Copy(NamedTuple):
    path: Path
    source: int
    size: int
    alias: str
    target: int


# Bound sortable metadata independently of model size. Data goes straight to
# borrowed spill buffers. Even disk-backed spill borrows at most one chunk total.
MAX_PENDING_RANGES = 32768
RANGE_METADATA_BYTES = 16 << 20
_PARALLEL_READ_BYTES = 8 << 20


def _batches(
    copies: Iterable[_Copy], max_bytes: int, max_buffers: int
) -> Iterator[list[_Copy]]:
    batch: list[_Copy] = []
    size = 0
    end = 0
    for item in copies:
        if batch and (
            item.source != end
            or size + item.size > max_bytes
            or len(batch) >= max_buffers
        ):
            yield batch
            batch = []
            size = 0
        batch.append(item)
        size += item.size
        end = item.source + item.size
    if batch:
        yield batch


def read_into(fd: int, offset: int, buffers: list[memoryview]) -> None:
    """Fill consecutive buffers from a file offset, consuming the buffer list."""
    while buffers:
        size = os.preadv(fd, buffers, offset)
        if not size:
            raise EOFError("checkpoint ended before the declared tensor range")
        offset += size
        consumed = 0
        for buffer in buffers:
            if size < len(buffer):
                break
            size -= len(buffer)
            consumed += 1
        del buffers[:consumed]
        if size:
            buffers[0] = buffers[0][size:]


def read_file_rows(spans: Iterable[FileRange] | None, target: torch.Tensor) -> bool:
    """Scatter one contiguous file extent into the rows of a strided CPU matrix.

    Return False when the source requires assembly or a dtype conversion, or
    when positional vector reads are unavailable. The caller owns the target
    storage until this synchronous read completes.
    """
    if spans is None or not hasattr(os, "preadv"):
        return False
    parts = iter(spans)
    span = next(parts, None)
    if span is None or next(parts, None) is not None:
        return False
    if target.device.type != "cpu" or target.ndim != 2:
        raise ValueError("checkpoint row reads require a CPU matrix")
    rows, columns = target.shape
    step = target.stride(0)
    if target.stride(1) != 1 or step < columns or not rows or not columns:
        raise ValueError("checkpoint rows must be contiguous and disjoint")
    if span.offset < 0 or span.nbytes != target.nbytes:
        raise ValueError("checkpoint range does not cover the destination rows")

    import torch

    # The matrix can start on either lane of a borrowed spill slice. Preserve
    # its storage offset and expose only the bytes through its last column.
    flat = target.as_strided(((rows - 1) * step + columns,), (1,))
    buffer = memoryview(flat.detach().view(torch.uint8).numpy())
    width = columns * target.element_size()
    stride = step * target.element_size()
    limit = max(1, os.sysconf("SC_IOV_MAX"))
    with span.path.open("rb", buffering=0) as stream:
        for first in range(0, rows, limit):
            buffers = [
                buffer[row * stride : row * stride + width]
                for row in range(first, min(rows, first + limit))
            ]
            read_into(stream.fileno(), span.offset + first * width, buffers)
    return True


def _read_batch(
    helper: ThreadPoolExecutor, fd: int, offset: int, buffers: list[memoryview]
) -> None:
    if len(buffers) != 1 or buffers[0].nbytes <= _PARALLEL_READ_BYTES:
        read_into(fd, offset, buffers)
        return
    # A large, contiguous tensor can use a second reader without borrowing
    # another spill buffer. Join it before the caller releases the lease.
    buffer = buffers[0]
    middle = buffer.nbytes // 2
    second = helper.submit(read_into, fd, offset + middle, [buffer[middle:]])
    try:
        read_into(fd, offset, [buffer[:middle]])
    finally:
        second.result()


def fill_file_ranges(
    targets: Iterable[tuple[str, TensorChunk, int]],
    ranges: CheckpointRanges,
    spill: SpillStorage,
    chunk_bytes: int,
) -> set[str]:
    """Fill independently mapped tensors. Others retain their scalar callback."""
    completed = set()
    pending: list[_Copy] = []
    max_buffers = max(1, os.sysconf("SC_IOV_MAX"))

    def drain() -> None:
        pending.sort(key=attrgetter("path", "source"))
        with ThreadPoolExecutor(max_workers=1) as helper:
            for path, file_copies in groupby(pending, key=attrgetter("path")):
                with path.open("rb", buffering=0) as stream:
                    for batch in _batches(file_copies, chunk_bytes, max_buffers):
                        with ExitStack() as leases:
                            buffers = []
                            for item in batch:
                                value = leases.enter_context(
                                    spill.buffer(
                                        item.alias,
                                        item.target,
                                        item.size,
                                        read=False,
                                        write=True,
                                    )
                                )
                                buffers.append(memoryview(value.numpy()))
                            _read_batch(
                                helper, stream.fileno(), batch[0].source, buffers
                            )
        pending.clear()

    for alias, request, elements in targets:
        spans = ranges(request, elements)
        if spans is None:
            continue
        length = elements * request.dtype.itemsize
        target = 0
        for span in spans:
            if span.offset < 0 or span.nbytes <= 0 or span.nbytes > length - target:
                raise ValueError(f"invalid checkpoint file range for {request.name}")
            for start in range(0, span.nbytes, chunk_bytes):
                size = min(chunk_bytes, span.nbytes - start)
                pending.append(
                    _Copy(span.path, span.offset + start, size, alias, target)
                )
                target += size
                if len(pending) == MAX_PENDING_RANGES:
                    drain()
        if target != length:
            raise ValueError(f"checkpoint ranges do not cover {request.name}")
        completed.add(alias)
    drain()
    return completed
