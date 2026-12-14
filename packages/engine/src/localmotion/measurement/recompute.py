"""Observe backward phases separately from the samples used to price a task."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from localmotion.diagnostics.recompute import BackwardWork, RecordWork


class WorkSample:
    """Reuse CUDA events warmed during the preceding allocator observation."""

    def __init__(self) -> None:
        self.events: list[torch.cuda.Event] = []
        self.stream = torch.cuda.current_stream()
        self.index = 0

    def _record(self) -> torch.cuda.Event:
        if self.index == len(self.events):
            self.events.append(torch.cuda.Event(enable_timing=True))  # type: ignore[no-untyped-call]
        event = self.events[self.index]
        self.index += 1
        event.record(self.stream)
        return event

    def observe(self, function: Callable[..., Any], *args: Any) -> Any:
        self.index = 0
        self.work = RecordWork(self._record)
        with self.work.capture():
            self.start = self._record()
            result = function(*args)
            self.end = self._record()
            return result

    def resolve(self) -> BackwardWork | None:
        def elapsed(event: torch.cuda.Event) -> int:
            return round(float(self.start.elapsed_time(event)) * 1e6)

        return self.work.resolve(elapsed, elapsed(self.end))
