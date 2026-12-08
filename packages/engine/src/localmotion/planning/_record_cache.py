"""Bounded reuse of immutable allocation and transfer records during a Plan search."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from localmotion.ir import TransferPhase, TransferSpec
from localmotion.planning.memory_search.admission import TaskAllocationStep


class PlanningRecords:
    def __init__(self) -> None:
        # Allocation records can name individual output aliases. Transfer recipes
        # repeat across many more tasks for each distinct size and timing.
        self.allocation = lru_cache(maxsize=131072, typed=True)(TaskAllocationStep)
        self.phase = lru_cache(maxsize=1024, typed=True)(TransferPhase)
        self.transfer = lru_cache(maxsize=1024, typed=True)(TransferSpec)


_current: ContextVar[PlanningRecords | None] = ContextVar(
    "planning_records", default=None
)


def planning_records() -> PlanningRecords:
    """Use a family's records, or a temporary set for an individual planning pass."""
    return _current.get() or PlanningRecords()


@contextmanager
def sharing_planning_records() -> Iterator[None]:
    token = _current.set(planning_records())
    try:
        yield
    finally:
        _current.reset(token)
