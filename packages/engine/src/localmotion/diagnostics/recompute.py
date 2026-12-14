"""Device intervals within a backward. No dependency on graph-pair selection."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

# A generated wrapper reads this once per invocation. The executor arms it
# only on the calling thread, and only for observation or an explicit trace.
active: ContextVar[Callable[[str], None] | None] = ContextVar(
    "localmotion_backward_work", default=None
)
type WorkIntervals = tuple[tuple[int, int, str], ...]


@dataclass(frozen=True, slots=True)
class BackwardWork:
    """Nanoseconds from task start. Gaps are ordinary derivative work."""

    duration_ns: int
    intervals: WorkIntervals

    def __post_init__(self) -> None:
        if type(self.duration_ns) is not int or self.duration_ns < 0:
            raise ValueError("invalid backward duration")
        previous = 0
        for start, end, kind in self.intervals:
            if (
                type(start) is not int
                or type(end) is not int
                or not previous <= start < end <= self.duration_ns
                or kind not in ("recompute", "mixed", "unknown")
            ):
                raise ValueError("invalid backward interval")
            previous = end

    def as_dict(self) -> dict[str, object]:
        return {"duration_ns": self.duration_ns, "intervals": self.intervals}


class RecordWork[T]:
    """Record one marker per phase transition. Resolve only after completion."""

    def __init__(self, record: Callable[[], T]):
        self.record = record
        self.changes: list[tuple[str, T]] = []
        self.phase: str | None = None

    def mark(self, phase: str) -> None:
        if phase != (self.phase or "backward"):
            self.changes.append((phase, self.record()))
        self.phase = phase

    @contextmanager
    def capture(self) -> Iterator[None]:
        token = active.set(self.mark)
        try:
            yield
        finally:
            active.reset(token)

    def resolve(
        self, elapsed: Callable[[T], int], duration_ns: int
    ) -> BackwardWork | None:
        if self.phase != "backward" or not duration_ns:
            # Uninstrumented executables (including older saved Plans) and
            # incomplete traces must never be mistaken for zero replay.
            return None
        spans = []
        last = 0
        previous = "backward"
        for kind, event in self.changes:
            end = min(duration_ns, max(last, elapsed(event)))
            if previous != "backward" and end > last:
                spans.append((last, end, previous))
            previous, last = kind, end
        return BackwardWork(duration_ns, tuple(spans))


def task_intervals(
    record: Mapping[str, Any] | None, span_ns: int, *, simulated: bool
) -> WorkIntervals | None:
    """Scale isolated samples only when predicting a task.

    Runtime uses direct offsets from its start marker. The outer clock
    measures both task boundaries relative to the step origin and can
    round the last few nanoseconds differently.
    """
    if record is None or not record.get("duration_ns"):
        return None
    work = BackwardWork(record["duration_ns"], tuple(record["intervals"]))

    def place(offset: int) -> int:
        if simulated:
            return round(offset * span_ns / work.duration_ns)
        return min(offset, span_ns)

    return tuple(
        (place(start), place(end), kind) for start, end, kind in work.intervals
    )
