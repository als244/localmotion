"""Portable planning scenarios, independent of the runtime and backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal

from .._records import Record, integer, number, record, text


@dataclass(frozen=True, kw_only=True)
class OverlapRates(Record):
    """Relative speeds while a collective and other work run together.

    Every supplied rate must be in (0, 1]. One means the operation runs at
    normal speed. A rate of 0.8 means it does 80% of its usual work during
    the overlapping interval. Omitted rates inherit the existing calibration.

    Parameters
    ----------
    scope : {"intra_node", "inter_node"}, optional
        Match a group within a node or spanning nodes. Omit for both.
    operation : {"all_gather", "reduce_scatter", "all_reduce"}, optional
        Match only this collective.
    group_size : int, optional
        Number of participating ranks in a group, at least two.
    min_bytes, max_bytes : int, optional
        Inclusive bounds on the full padded tensor in bytes.
    compute, collective_during_compute : float, optional
        Task and collective progress during computation.
    fetch, evict : float, optional
        Host copy progress when only that direction overlaps a collective.
    concurrent_fetch, concurrent_evict : float, optional
        Host copy progress relative to the bidirectional rates when both
        directions overlap a collective.
    collective_during_fetch, collective_during_evict : float, optional
        Collective progress with one host copy direction.
    collective_during_both : float, optional
        Collective progress during simultaneous fetch and eviction.
    """

    scope: Literal["intra_node", "inter_node"] | None = None
    operation: Literal["all_gather", "reduce_scatter", "all_reduce"] | None = None
    group_size: int | None = None
    min_bytes: int | None = None
    max_bytes: int | None = None
    compute: float | None = None
    collective_during_compute: float | None = None
    fetch: float | None = None
    evict: float | None = None
    concurrent_fetch: float | None = None
    concurrent_evict: float | None = None
    collective_during_fetch: float | None = None
    collective_during_evict: float | None = None
    collective_during_both: float | None = None

    def __post_init__(self) -> None:
        if self.scope not in (None, "intra_node", "inter_node"):
            raise ValueError("unknown overlap scope")
        if self.operation not in (None, "all_gather", "reduce_scatter", "all_reduce"):
            raise ValueError("unknown overlap operation")
        if self.group_size is not None:
            integer(self.group_size, "group_size", minimum=2)
        if self.min_bytes is not None:
            integer(self.min_bytes, "min_bytes")
        if self.max_bytes is not None:
            integer(self.max_bytes, "max_bytes", minimum=self.min_bytes or 0)
        supplied = False
        for name, value in self.to_dict().items():
            if name not in (
                "scope",
                "operation",
                "group_size",
                "min_bytes",
                "max_bytes",
            ):
                supplied = True
                if not 0 < number(value, name) <= 1:
                    raise ValueError(f"{name} must be in (0, 1]")
        if not supplied:
            raise ValueError("an overlap rule needs at least one rate")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in super().to_dict().items() if v is not None}


@dataclass(frozen=True)
class TransferRates(Record):
    """A named planning scenario with absolute GPU/spill or network rates.

    Omitted rates and latencies inherit the measurements for each program.

    Parameters
    ----------
    name : str
        Scenario label in the plan report.
    fetch_gib_per_second, evict_gib_per_second : float, optional
        Solo spill-to-device and device-to-spill throughput in GiB/s.
    fetch_concurrent_gib_per_second, evict_concurrent_gib_per_second : float, optional
        Directional throughput when fetch and eviction run concurrently.
    fetch_latency_seconds, evict_latency_seconds : float, optional
        Launch latency for each direction in seconds.
    scale_up_gib_per_second, scale_out_gib_per_second : float, optional
        Intra-node and inter-node collective bandwidth in GiB/s.
    scale_up_latency_seconds, scale_out_latency_seconds : float, optional
        Intra-node and inter-node collective latency in seconds.
    overlap : OverlapRates or sequence of OverlapRates, optional
        Rules for interference between collectives, computation and host
        copies. Later matching rules override earlier ones field by field.
    mode : {"override", "missing"}, default "override"
        Replace matching timings or fill only missing calibrations. Missing
        mode preserves measured collective durations and interpolated task
        curves, including those with a progress rate of one.
    """

    name: str
    fetch_gib_per_second: float | None = None
    evict_gib_per_second: float | None = None
    fetch_concurrent_gib_per_second: float | None = None
    evict_concurrent_gib_per_second: float | None = None
    fetch_latency_seconds: float | None = None
    evict_latency_seconds: float | None = None
    scale_up_gib_per_second: float | None = None
    scale_out_gib_per_second: float | None = None
    scale_up_latency_seconds: float | None = None
    scale_out_latency_seconds: float | None = None

    overlap: OverlapRates | Sequence[OverlapRates] = ()
    mode: Literal["override", "missing"] = "override"

    def __post_init__(self) -> None:
        text(self.name, "communication name")
        if self.name == "measured":
            raise ValueError("measured identifies the captured communication rates")
        if self.mode not in ("override", "missing"):
            raise ValueError("communication mode must be override or missing")
        rules = self.overlap
        if isinstance(rules, (Mapping, OverlapRates)):
            rules = (rules,)
        if not isinstance(rules, (tuple, list)):
            raise TypeError("overlap must be an OverlapRates or a sequence of rules")
        object.__setattr__(
            self,
            "overlap",
            tuple(record(OverlapRates, rule, "overlap") for rule in rules),
        )
        if not self.overrides() and not rules:
            raise ValueError("a communication scenario needs a rate or latency")

    @property
    def overlap_rules(self) -> Sequence[OverlapRates]:
        """Return the rules in order, including a single rule as a sequence."""
        assert not isinstance(self.overlap, OverlapRates)
        return self.overlap

    def overrides(self) -> dict[str, float]:
        """Return the supplied rates in bytes/s and latencies in seconds.

        Returns
        -------
        dict
            The physical communication fields supplied by the caller.
        """
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ("name", "mode", "overlap") or value is None:
                continue
            number(value, field.name, minimum=0)
            if field.name.endswith("_gib_per_second"):
                value *= 1 << 30
                number(value, field.name, minimum=1)
            values[field.name.replace("_gib_per_second", "_bytes_per_second")] = value
        return values

    def to_dict(self) -> dict[str, Any]:
        # Preserve the serialized identity of existing planning cases.
        result = super().to_dict()
        if not self.overlap:
            del result["overlap"]
        if self.mode == "override":
            del result["mode"]
        return result
