"""Look ahead across both microbatches and successive worker invocations."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Thread
from typing import TYPE_CHECKING

import numpy as np

from localmotion.orchestration.launch.row_hints import MAX_FRAMES, row_address
from localmotion.planning.training.order import coordinates
from localmotion.training.inputs.adapters import InputBinding
from localmotion.training.inputs.spool import SpooledFrame
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.payload import MEDIA_TYPE
from localmotion_client.protocol.requests import ArtifactRef

if TYPE_CHECKING:
    from localmotion.artifacts.plan import Plan
    from localmotion.execution.file_cache import FileRowCache


@dataclass(frozen=True)
class Visits:
    groups: tuple[tuple[int, ...], ...]
    tasks: dict[str, tuple[int, int]]


def visits(plan: Plan, width: int) -> Visits:
    """Group consecutive accesses to at most width distinct input frames.

    Use only selected tasks. A replay can revisit the same bank in any order.
    A wider traversal can require another fill on the reverse pass.
    """
    bindings = plan.program.bindings
    tables = set(bindings.get("mapped_prefetch", ()))
    objects = {o.object_id for o in plan.program.objects if o.alias_group_id in tables}
    forward = {
        name: i
        for i, group in enumerate(bindings.get("forward_templates", ()))
        for name in group
    }
    groups: list[list[int]] = []
    tasks = {}
    for task in plan._costed_program.selected_tasks(plan.selections):
        if objects.isdisjoint(task.inputs):
            continue
        key = task.task_id
        location = coordinates(bindings["task_names"].get(key, ""))
        frame = forward.get(key) if location is None else location[0]
        if frame is None:
            # No trustworthy association. Keep device indices authoritative.
            return Visits((), {})
        if not groups or (frame not in groups[-1] and len(groups[-1]) == width):
            groups.append([])
        if frame not in groups[-1]:
            groups[-1].append(frame)
        tasks[key] = len(groups) - 1, groups[-1].index(frame)
    return Visits(tuple(map(tuple, groups)), tasks)


@dataclass(frozen=True)
class Fill:
    frame: SpooledFrame
    slot: int
    ready: Future[dict[FileRowCache, int]]


class RowPrefetch:
    """One serial writer splits each table's pinned lease into two windows.

    The listener can offer the first window of a queued invocation. Only
    the worker can claim that window, after matching the verified input.
    The next window is writable once every read of the previous window has
    been issued. The writer waits on the last read event before changing it.
    """

    def __init__(
        self,
        root: Path,
        rank: int,
        tables: Mapping[str, FileRowCache],
        bindings: Sequence[InputBinding],
        budget: BufferBudget,
    ) -> None:
        self._tables = tables
        self._bindings = bindings
        self._budget = budget
        self.width = min(table.width for table in tables.values())
        self._writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ssd-writer"
        )
        self._available = Condition()
        self._stop = Event()
        self._paused = False
        self._pending: tuple[Fill, ...] = ()
        self._base = 0
        self._group = 0
        self._generation = 0
        self._path = root / f"rows-{rank}.sock"
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            with row_address(root, rank) as address:
                self._socket.bind(address)
            self._socket.settimeout(0.1)
            self._thread = Thread(target=self._listen, name="ssd-lookahead")
            self._thread.start()
        except BaseException:
            self._socket.close()
            self._writer.shutdown()
            raise

    def _listen(self) -> None:
        while not self._stop.is_set():
            try:
                data, fds, _, _ = socket.recv_fds(
                    self._socket, 64 * MAX_FRAMES, MAX_FRAMES
                )
            except TimeoutError:
                continue
            try:
                if not fds or len(data) != 64 * len(fds):
                    continue
                frames = []
                for i, fd in enumerate(fds[: self.width]):
                    path = Path(f"/proc/self/fd/{fd}")
                    size = path.stat().st_size
                    with path.open("rb") as stream:
                        for binding in self._bindings:
                            frame = binding.frame
                            if size != frame.size.wire:
                                continue
                            stream.seek(16)
                            if stream.read(len(frame.header)) == frame.header:
                                digest = data[64 * i : 64 * (i + 1)].decode("ascii")
                                ref = ArtifactRef("prefetch", digest, size, MEDIA_TYPE)
                                frames.append(SpooledFrame(path, binding, ref))
                                break
                        else:
                            break
                if frames:
                    self._offer(frames)
            except Exception:
                logging.getLogger(__name__).warning(
                    "SSD lookahead missed", exc_info=True
                )
            finally:
                for fd in fds:
                    os.close(fd)

    def _offer(self, frames: Sequence[SpooledFrame]) -> None:
        with self._available:
            generation = self._generation
            self._available.wait_for(
                lambda: (
                    self._stop.is_set()
                    or generation != self._generation
                    or (not self._paused and not self._pending)
                )
            )
            if self._stop.is_set() or generation != self._generation:
                return
            fills = self._pending = self._submit(frames)
        # Hold the borrowed descriptors through the last speculative read.
        wait([fill.ready for fill in fills])
        for fill in fills:
            fill.ready.result()

    def _fill(self, frame: SpooledFrame, slot: int) -> dict[FileRowCache, int]:
        exact = {}
        for table in self._tables.values():
            table.bank(slot).wait_for_read()
        try:
            with frame.read(self._budget) as snapshot:
                arrays = frame.binding.frame_arrays(snapshot)
                for name, table in self._tables.items():
                    hint = frame.binding.adapter.row_lookups.get(name)
                    if hint is None:
                        continue
                    request = np.asarray(hint.indices(arrays)).reshape(-1)
                    if request.size > hint.rows:
                        raise ValueError("SSD row lookup exceeds its declared bound")
                    table.bank(slot).resolve(request)
                    if hint.exact:
                        exact[table] = int(request.size)
        except Exception:
            # The device-index path retries missing rows at actual use.
            logging.getLogger(__name__).warning(
                "SSD frame preparation missed", exc_info=True
            )
            return {}
        return exact

    def _submit(self, frames: Sequence[SpooledFrame]) -> tuple[Fill, ...]:
        return tuple(
            Fill(f, self._base + i, self._writer.submit(self._fill, f, self._base + i))
            for i, f in enumerate(frames)
        )

    def _enqueue(self, group: int) -> tuple[Fill, ...]:
        frames = tuple(self._frames[i] for i in self._visits.groups[group])
        with self._available:
            fills = self._pending
            self._pending = ()
            if len(fills) != len(frames) or any(
                f.frame.reference.sha256 != frame.reference.sha256
                or f.frame.binding is not frame.binding
                for f, frame in zip(fills, frames, strict=True)
            ):
                fills = self._submit(frames)
            self._base = self.width - self._base
            return fills

    def _lookahead(self) -> None:
        if self._group + 1 < len(self._visits.groups):
            self._next = self._enqueue(self._group + 1)
        else:
            # Earlier windows have no further task uses. The inactive half
            # can now accept a speculative offer for the following update.
            with self._available:
                self._paused = False
                self._available.notify_all()

    def select(self, table: FileRowCache, task: str) -> tuple[FileRowCache, int]:
        group, index = self._visits.tasks[task]
        if group != self._group:
            if group != self._group + 1:
                raise RuntimeError("unexpected SSD lookup traversal")
            self._group = group
            self._current = self._next
            self._lookahead()
        fill = self._current[index]
        return table.bank(fill.slot), fill.ready.result().get(table, 0)

    @contextmanager
    def invocation(
        self, frames: Sequence[SpooledFrame], order: Visits
    ) -> Iterator[None]:
        from localmotion.pytorch.file_embedding import active_rows

        if not order.groups:
            self.invalidate()
            yield
            return
        with self._available:
            self._paused = True
        self._frames = frames
        self._visits = order
        self._group = 0
        self._current = self._enqueue(0)
        self._lookahead()
        token = active_rows.set(self.select)
        try:
            yield
        finally:
            active_rows.reset(token)
            self._frames = ()
            self._current = self._next = ()

    def invalidate(self) -> None:
        with self._available:
            self._paused = True
            self._pending = ()
            self._generation += 1
            self._available.notify_all()
        self._writer.submit(lambda: None).result()

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        with self._available:
            self._available.notify_all()
        self._thread.join()
        self._writer.shutdown()
        self._tables = {}
        self._socket.close()
        self._path.unlink(missing_ok=True)
