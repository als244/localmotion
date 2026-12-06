"""Portable setup keywords, resolved by installed server components."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, Self, cast

from .._records import Record, record, text
from ..config import (
    BatchConfig,
    Execution,
    Memory,
    Model,
    Objective,
    Operation,
    Optimizer,
    WorkerSettings,
)
from ..config.preparation import PHASE_ARGUMENTS, PresetDefaults, phase_options
from ..parallelism import Parallelism

_AUTOMATIC_MEMORY = Memory(0, 0)


@dataclass(frozen=True)
class TrainingSetup(Record):
    """Workload settings shared by build, measurement and training.

    Pass it to `~localmotion.build_training` or as ``config`` to
    `ServiceClient.create_training_client`. The installed workload supplies
    defaults for omitted settings.

    Parameters
    ----------
    model : Model
        Model, configuration and optional initialization.
    objective : Objective
        Loss to optimize.
    global_batch : BatchConfig or sequence of BatchConfig, optional
        Update limits for a combined service run. With separate phases,
        supply these to CPU planning.
    memory : Memory, optional
        Default device and spill budgets for a combined service run. With
        separate phases, supply the execution budgets to CPU planning.
    optimizer : Optimizer, optional
        Update rule and precision of the training state.
    execution : Execution, optional
        Runtime settings for training workers.
    operations : mapping of str to sequence, optional
        Operations to prepare and their output sets.
    workers : sequence of WorkerSettings, optional
        Per-rank settings such as memory and input share. Pass physical device
        selectors as ``worker_resources`` when connecting to the service.
    """

    model: Model
    objective: Objective
    global_batch: BatchConfig | Sequence[BatchConfig] | None = None
    memory: Memory = _AUTOMATIC_MEMORY
    optimizer: Optimizer | None = None
    execution: Execution | None = None
    operations: Mapping[str, Sequence[str | Operation]] | None = None
    workers: Sequence[WorkerSettings] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        if self.operations is not None:
            # Canonical JSON sorts object keys. An ordered entry list preserves
            # the same operation/default sequence as direct CPU resolution.
            value["operations"] = [
                {"operation": key, "outputs": items}
                for key, items in value["operations"].items()
            ]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        if not isinstance(value, Mapping):
            raise TypeError("TrainingSetup requires an object")
        value = dict(value)
        if "batch" in value:
            if "global_batch" in value:
                raise ValueError("duplicate global batch fields")
            value["global_batch"] = value.pop("batch")
        if "prepare" in value or "parallelism" in value:
            saved, layout = value.pop("prepare", None), value.pop("parallelism", None)
            request = TrainingRequest.from_workload(
                TrainingSetup.from_dict(value),
                None if saved is None else record(PresetDefaults, saved, "prepare"),
            )
            return cast(
                Self,
                replace(
                    request,
                    layout=Parallelism.from_dict(layout)
                    if layout is not None
                    else None,
                ),
            )
        entries = value.get("operations")
        if entries is not None:
            if not isinstance(entries, (list, tuple)) or len(entries) > 4096:
                raise ValueError("wire operations require a bounded ordered entry list")
            operations = {}
            for entry in entries:
                if not isinstance(entry, Mapping) or set(entry) != {
                    "operation",
                    "outputs",
                }:
                    raise ValueError("invalid ordered operation entry")
                key = text(entry["operation"], "operation")
                if key in operations:
                    raise ValueError("duplicate operation entry")
                operations[key] = entry["outputs"]
            value["operations"] = operations
        return super().from_dict(value)

    def __post_init__(self) -> None:
        for name, cls in (
            ("model", Model),
            ("objective", Objective),
            ("memory", Memory),
            ("optimizer", Optimizer),
            ("execution", Execution),
        ):
            value = getattr(self, name)
            if value is not None or name in ("model", "objective", "memory"):
                object.__setattr__(self, name, record(cls, value, name))
        batch = self.global_batch
        batches: tuple[BatchConfig, ...]
        if isinstance(batch, (BatchConfig, Mapping)):
            batches = (record(BatchConfig, batch, "global_batch"),)
        elif isinstance(batch, (tuple, list)) and 1 <= len(batch) <= 4096:
            batches = tuple(record(BatchConfig, item, "global_batch") for item in batch)
        elif batch is not None:
            raise ValueError("global_batch requires one or at most 4096 batch options")
        if batch is not None:
            object.__setattr__(self, "global_batch", batches)
        if self.operations is not None:
            if not isinstance(self.operations, Mapping):
                raise TypeError("operations requires a mapping")
            operations = {}
            for key, values in self.operations.items():
                text(key, "operation")
                if (
                    not isinstance(values, (tuple, list))
                    or not 1 <= len(values) <= 4096
                ):
                    raise ValueError(
                        "operation requires a nonempty bounded output list"
                    )
                operations[key] = tuple(
                    text(value, "output set")
                    if isinstance(value, str)
                    else record(Operation, value, "operation")
                    for value in values
                )
            object.__setattr__(self, "operations", MappingProxyType(operations))
        if self.workers is not None:
            if (
                not isinstance(self.workers, (tuple, list))
                or not 1 <= len(self.workers) <= 1024
            ):
                raise ValueError(
                    "workers requires a nonempty bounded sequence of WorkerSettings"
                )
            resolved_workers = tuple(
                record(WorkerSettings, item, "worker") for item in self.workers
            )
            if any(item.resources is not None for item in resolved_workers):
                raise ValueError(
                    "portable TrainingSetup.workers cannot carry physical resources; "
                    "pass worker_resources on TrainingDescription or TrainingCreation"
                )
            object.__setattr__(self, "workers", resolved_workers)


@dataclass(frozen=True)
class TrainingRequest(TrainingSetup):
    """Internal request carrying a workload and the options supplied to a call."""

    phase_options: PresetDefaults | None = None
    layout: Parallelism | None = field(default=None, kw_only=True)

    def by_layout(self) -> tuple["TrainingRequest", ...]:
        if self.phase_options is None:
            return (self,)
        return tuple(
            replace(
                self,
                layout=layout or self.layout,
                phase_options=replace(self.phase_options, candidates=geometries),
            )
            for layout, geometries in self.phase_options.candidates.by_layout()
        )

    @classmethod
    def from_workload(
        cls, workload: TrainingSetup, options: PresetDefaults | None
    ) -> Self:
        return cls(
            **{
                field.name: getattr(workload, field.name)
                for field in fields(TrainingSetup)
            },
            phase_options=options,
        )

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        value["batch"] = value.pop("global_batch")
        value.pop("layout")
        value["parallelism"] = None if self.layout is None else self.layout.to_dict()
        value["prepare"] = value.pop("phase_options")
        return value

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.phase_options is not None:
            object.__setattr__(
                self,
                "phase_options",
                record(PresetDefaults, self.phase_options, "phase options"),
            )


def training_request(
    workload: TrainingSetup | None, keywords: Mapping[str, Any]
) -> TrainingRequest:
    """Bind phase options on the call while keeping the reusable workload separate."""
    options = {key: value for key, value in keywords.items() if key in PHASE_ARGUMENTS}
    fields = {
        key: value for key, value in keywords.items() if key not in PHASE_ARGUMENTS
    }
    if workload is not None and "global_batch" in fields:
        if workload.global_batch is not None:
            raise ValueError("global_batch was already supplied on the workload")
        workload = replace(workload, global_batch=fields.pop("global_batch"))
    if workload is not None and fields:
        raise ValueError("config cannot be combined with overlapping workload keywords")
    if isinstance(workload, TrainingRequest):
        if options and workload.phase_options is not None:
            raise ValueError("phase options were already supplied")
        return (
            replace(workload, phase_options=phase_options(options))
            if options
            else workload
        )
    return TrainingRequest.from_workload(
        workload or TrainingSetup(**fields), phase_options(options) if options else None
    )
