"""Immutable resolved phase settings; inspectable without the engine or models."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Self

from .._records import Record, Value, integer, mapping, record, text
from ..config.batch import BatchConfig
from ..config.preparation import (
    BuildCase,
    MeasurementConfig,
    PlanningOptions,
    positive_choices,
)
from .components import ComponentSource

PREPARATION_MEDIA_TYPE = "application/vnd.localmotion.operator_preparation+zip"


@dataclass(frozen=True)
class CaptureGeometry(Record):
    """Inputs to the installed buffer and representative-data hooks at capture.

    Older measurements ran these hooks with their original batch scenarios and
    counts. Keep those exact inputs when composing a different update on CPU.
    A new standalone Build captures one round across the input partitions.
    """

    batches: Sequence[BatchConfig]
    microbatch_counts: Sequence[int]
    microbatch_limits: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.batches, (list, tuple))
            or not 1 <= len(self.batches) <= 4096
        ):
            raise ValueError("capture requires a bounded set of input scenarios")
        object.__setattr__(
            self,
            "batches",
            tuple(record(BatchConfig, b, "batch") for b in self.batches),
        )
        counts = positive_choices(self.microbatch_counts, "capture microbatch counts")
        if counts is None:
            raise ValueError("capture requires microbatch counts")
        object.__setattr__(self, "microbatch_counts", counts)
        limits = mapping(self.microbatch_limits, "microbatch_limits")
        for name, value in limits.items():
            integer(value, name, minimum=1)
        object.__setattr__(self, "microbatch_limits", limits)


@dataclass(frozen=True)
class ResolvedPreparation(Record):
    """A run's preparation settings with every default filled in.

    Found as the ``preparation`` of `ResolvedTraining`.

    Parameters
    ----------
    preset : str
        The preparation preset that supplied the defaults.
    source : ComponentSource
        The pinned source of that preset.
    cases : sequence of BuildCase
        Every build case, each with its ``partition``, ``chunking`` and
        ``graph_pair_policy`` chosen.
    measurement : MeasurementConfig
        Measurement settings.
    planning : PlanningOptions
        Planning settings, with ``microbatch_counts``, ``search`` and
        ``workers`` set.
    origins : mapping of str to str
        Where each setting came from, by dotted setting name such as
        ``"planning.microbatch_counts"``: ``"explicit"``, ``"preset"`` or
        ``"engine_default"``.
    reuse : mapping, default {}
        Earlier measurements to reuse, as from `PreparationHandle.reuse`.
        Empty when none.
    external_headroom_bytes : int, default 512 << 20
        Device memory reserved on each worker outside its execution pool, in
        bytes (512 MiB by default).
    """

    preset: str
    source: ComponentSource
    cases: Sequence[BuildCase]
    measurement: MeasurementConfig
    planning: PlanningOptions
    origins: Mapping[str, Literal["explicit", "preset", "engine_default"]]
    reuse: Mapping[str, Value] = field(default_factory=dict)
    external_headroom_bytes: int = 512 << 20

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        if isinstance(value, Mapping) and "profiling" in value:
            value = dict(value)
            if "measurement" in value:
                raise ValueError("duplicate measurement configuration")
            value["measurement"] = value.pop("profiling")
            origins = dict(value.get("origins", {}))
            if "profiling" in origins:
                origins["measurement"] = origins.pop("profiling")
                value["origins"] = origins
        return super().from_dict(value)

    def __post_init__(self) -> None:
        text(self.preset, "preset")
        integer(self.external_headroom_bytes, "external_headroom_bytes")
        for name, kind in (
            ("source", ComponentSource),
            ("measurement", MeasurementConfig),
            ("planning", PlanningOptions),
        ):
            object.__setattr__(self, name, record(kind, getattr(self, name), name))
        if not isinstance(self.cases, (list, tuple)) or not self.cases:
            raise ValueError("resolved preparation requires complete build cases")
        cases = tuple(record(BuildCase, item, "case") for item in self.cases)
        for index, case in enumerate(cases):
            if (
                not {"partition", "chunking", "graph_pair_policy"}
                <= case.build.values.keys()
            ):
                raise ValueError("resolved build cases require every phase choice")
            if case in cases[:index]:
                raise ValueError("resolved build cases must be distinct")
        if (
            self.planning.microbatch_counts is None
            or self.planning.search is None
            or self.planning.workers is None
        ):
            raise ValueError("resolved planning requires counts and search settings")
        origins = dict(self.origins)
        if any(
            not isinstance(k, str)
            or not k
            or v not in ("explicit", "preset", "engine_default")
            for k, v in origins.items()
        ):
            raise ValueError("unknown preparation origin")
        object.__setattr__(self, "cases", cases)
        object.__setattr__(self, "origins", MappingProxyType(origins))
        object.__setattr__(self, "reuse", mapping(self.reuse, "reuse"))
