"""Portable setup keywords, resolved by installed server components."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self

from .._records import Record, record, text
from ..config import (
    BatchConfig,
    Execution,
    Memory,
    Model,
    Objective,
    Operation,
    Optimizer,
    Preparation,
    WorkerSettings,
)
from ..parallelism import Parallelism


@dataclass(frozen=True)
class TrainingSetup(Record):
    model: Model
    objective: Objective
    batch: BatchConfig | Sequence[BatchConfig]
    memory: Memory
    optimizer: Optimizer | None = None
    parallelism: Parallelism | None = None
    execution: Execution | None = None
    operations: Mapping[str, Sequence[str | Operation]] | None = None
    prepare: Preparation | None = None
    workers: Sequence[WorkerSettings] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        if self.parallelism is not None:
            value["parallelism"] = self.parallelism.to_dict()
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
        parallelism = value.get("parallelism")
        if parallelism is not None and isinstance(parallelism, Mapping):
            value["parallelism"] = Parallelism.from_dict(parallelism)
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
            ("prepare", Preparation),
        ):
            value = getattr(self, name)
            if value is not None or name in ("model", "objective", "memory"):
                object.__setattr__(self, name, record(cls, value, name))
        batch = self.batch
        batches: tuple[BatchConfig, ...]
        if isinstance(batch, (BatchConfig, Mapping)):
            batches = (record(BatchConfig, batch, "batch"),)
        elif isinstance(batch, (tuple, list)) and 1 <= len(batch) <= 4096:
            batches = tuple(record(BatchConfig, item, "batch") for item in batch)
        else:
            raise ValueError("batch requires one or at most 4096 batch options")
        object.__setattr__(self, "batch", batches)
        if self.parallelism is not None and not isinstance(
            self.parallelism, Parallelism
        ):
            raise TypeError("parallelism must be Parallelism")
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
