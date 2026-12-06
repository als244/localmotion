"""Schema-owned capacity dimensions and per-worker resource budgets."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .._records import Record, Value, mapping, number


@dataclass(frozen=True)
class BatchConfig(Record):
    """Limits on one submitted batch, and hints for timing it.

    Parameters
    ----------
    limits : mapping of str to int or float
        Update-wide limits named by the input schema. In CPU planning, give
        the scheduled capacities. Per-datum maxima and record-count limits can
        be inferred from the measured microbatches. For instance, a model that counts
        images can declare ``{"max_examples": 64}``. Each limit applies to
        the whole batch across all workers and includes scheduled padding
        for capacities marked as scheduled.
    typical : mapping, default {}
        Workload-specific hints for the representative data used in measurement.
        For separate phases, supply hints in ``BuildCandidates.typical``.
        Fixed-shape stacked inputs need no hints.
    """

    limits: Mapping[str, Value]
    typical: Mapping[str, Value] = field(default_factory=dict)

    def __post_init__(self) -> None:
        limits = mapping(self.limits, "limits")
        if not limits:
            raise ValueError("limits must explicitly describe input capacity")
        for name, value in limits.items():
            number(value, f"limits.{name}", minimum=0)
        object.__setattr__(self, "limits", limits)
        object.__setattr__(self, "typical", mapping(self.typical, "typical"))


@dataclass(frozen=True)
class Memory(Record):
    """Memory budgets for each worker, in GiB.

    A budget of zero is automatic: the service sizes it when it describes the
    run, and the resolved settings hold the size. An automatic budget is 90%
    of the worker's share of the memory: its GPU's memory for ``device_gib``,
    and for ``spill_gib`` its node's host memory, less what the service and
    the run's workers hold there besides their spill pools, divided evenly
    among the node's GPUs.

    Parameters
    ----------
    device_gib : float
        Device memory budget per worker, in GiB. At least zero; zero is
        automatic. It covers the Plan's execution pool and fixed overhead,
        including memory reserved with ``external_headroom_bytes``.
    spill_gib : float
        Spill budget per worker, in GiB. At least zero; zero is automatic.
        The spill pool is pinned host memory for values the Plan moves off
        the device; a worker allocates its Plan's requirement plus a small
        margin, up to this budget.

    Raises
    ------
    ValueError
        If a budget is negative or not a finite number.
    """

    device_gib: float
    spill_gib: float

    def __post_init__(self) -> None:
        number(self.device_gib, "device_gib", minimum=0)
        number(self.spill_gib, "spill_gib", minimum=0)
