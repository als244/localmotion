"""Overlap read-only SSD lookups with the preceding worker invocation."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Condition, Event, Thread
from typing import TYPE_CHECKING

import numpy as np

from localmotion.orchestration.launch.row_hints import row_address
from localmotion.training.inputs.adapters import InputBinding
from localmotion.training.inputs.spool import SpooledFrame
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.payload import MEDIA_TYPE
from localmotion_client.protocol.requests import ArtifactRef

if TYPE_CHECKING:
    from localmotion.execution.file_cache import FileRowCache


class RowPrefetch:
    """One reader, one inactive bank per table and at most one prepared frame.

    The worker rotates buffers only between synchronized invocations. The reader
    never issues CUDA work. A late fill blocks just its first lookup. Actual
    device IDs still go through the cache's exact match and miss handling.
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
        self._pending: tuple[str, Event] | None = None
        self._busy: Event | None = None
        self._paused = False
        self._available = Condition()
        self._stop = Event()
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
            raise

    def _listen(self) -> None:
        while not self._stop.is_set():
            try:
                digest, fds, _, _ = socket.recv_fds(self._socket, 64, 1)
            except TimeoutError:
                continue
            if not fds:
                continue
            try:
                self._fill(digest.decode("ascii"), Path(f"/proc/self/fd/{fds[0]}"))
            except Exception:
                # A failed speculative read must not fail the current request.
                # Resolve will retry any missing rows on the actual lookup.
                logging.getLogger(__name__).warning(
                    "SSD lookahead missed", exc_info=True
                )
            finally:
                for fd in fds:
                    os.close(fd)

    def _fill(self, digest: str, path: Path) -> None:
        size = path.stat().st_size
        with path.open("rb") as stream:
            for binding in self._bindings:
                frame = binding.frame
                if size != frame.size.wire:
                    continue
                stream.seek(16)
                if stream.read(len(frame.header)) == frame.header:
                    break
            else:
                return
        with self._available:
            # A queued frame can arrive before the worker enters the current
            # call, e.g. while starting the profiler. Hold just its descriptor
            # until the pending bank rotates. Never wait on the GPU thread.
            self._available.wait_for(
                lambda: self._pending is None or self._paused or self._stop.is_set()
            )
            if self._paused or self._stop.is_set():
                return
            ready = Event()
            self._busy = ready
            self._pending = digest, ready
            targets = {
                name: table.inactive()
                for name, table in self._tables.items()
                if name in binding.adapter.row_lookups
            }
        try:
            ref = ArtifactRef("prefetch", digest, size, MEDIA_TYPE)
            with SpooledFrame(path, binding, ref).read(self._budget) as snapshot:
                arrays = binding.frame_arrays(snapshot)
                for name, bank in targets.items():
                    hint = binding.adapter.row_lookups[name]
                    request = np.asarray(hint.indices(arrays))
                    if request.size > hint.rows:
                        raise ValueError("SSD row hint exceeds its declared bound")
                    bank.resolve(request.reshape(-1))
        finally:
            ready.set()

    def begin(self, digest: str) -> None:
        """Only the verified first frame of the actual call may claim a fill."""
        with self._available:
            self._paused = False
            if self._pending is not None and self._pending[0] == digest:
                for table in self._tables.values():
                    table.activate(self._pending[1])
            self._pending = None
            self._available.notify_all()

    def invalidate(self) -> None:
        """Drain the only writer before a restore can replace the extents."""
        with self._available:
            self._paused = True
            self._pending = None
            self._available.notify_all()
            busy = self._busy
        if busy is not None:
            busy.wait()

    def close(self) -> None:
        if self._stop.is_set():
            return
        with self._available:
            self._stop.set()
            self._available.notify_all()
        self._thread.join()
        self._tables = {}
        self._socket.close()
        self._path.unlink(missing_ok=True)
