"""Immutable creation choices, separate from a computation's resolved settings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .._records import Record, record, text
from ..config import Execution, Resources, Weights
from .requests import ArtifactRef
from .runs import RunKind, organization
from .training import ResolvedTraining


@dataclass(frozen=True)
class PlanSelection(Record):
    """Select a member before registering its immutable execution reference."""

    name: str | None = None
    resources: Resources | None = None
    worker_resources: Sequence[Resources | None] = ()
    wait_for_resources: bool = False
    execution: Execution | None = None
    initialize: Weights | None = None
    checkpoint: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            text(self.name, "plan name")
        if type(self.wait_for_resources) is not bool:
            raise TypeError("wait_for_resources must be boolean")
        for name, kind in (
            ("resources", Resources),
            ("execution", Execution),
            ("initialize", Weights),
            ("checkpoint", ArtifactRef),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, record(kind, value, name))
        if (
            not isinstance(self.worker_resources, (list, tuple))
            or len(self.worker_resources) > 1024
        ):
            raise ValueError("worker_resources exceeds its bound")
        object.__setattr__(
            self,
            "worker_resources",
            tuple(
                None if v is None else record(Resources, v, "worker_resources")
                for v in self.worker_resources
            ),
        )


@dataclass(frozen=True)
class TrainingCreation(Record):
    config: ResolvedTraining
    plans: ArtifactRef | None = None
    checkpoint: ArtifactRef | None = None
    wait_for_resources: bool = False
    name: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    kind: RunKind = "training"
    resources: Resources | None = None
    worker_resources: Sequence[Resources | None] = ()
    build: ArtifactRef | None = None

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        if self.build is None:
            # Previously stored requests use their exact bytes as the run identity.
            del value["build"]
        return value

    def __post_init__(self) -> None:
        if self.kind not in ("training", "preparation", "planning"):
            raise ValueError("unknown creation kind")
        if self.kind != "training" and (
            self.plans is not None or self.checkpoint is not None
        ):
            raise ValueError("preparation jobs do not load Plans or checkpoints")
        object.__setattr__(
            self, "config", record(ResolvedTraining, self.config, "config")
        )
        if self.kind in ("planning", "training") and not self.config.batches:
            raise ValueError("supply global_batch for a planned training run")
        if self.resources is not None:
            object.__setattr__(
                self, "resources", record(Resources, self.resources, "resources")
            )
        if (
            not isinstance(self.worker_resources, (tuple, list))
            or len(self.worker_resources) > 1024
        ):
            raise ValueError("worker_resources exceeds its bound")
        resolved_wr = tuple(
            None if item is None else record(Resources, item, "worker_resources")
            for item in self.worker_resources
        )
        if any(
            item is not None and item.devices is not None and len(item.devices) != 1
            for item in resolved_wr
        ):
            raise ValueError(
                "per-worker resources.devices must select exactly one device"
            )
        object.__setattr__(self, "worker_resources", resolved_wr)
        if self.build is not None and self.kind != "preparation":
            raise ValueError("a build artifact belongs to a measurement request")
        for name in ("plans", "checkpoint", "build"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, record(ArtifactRef, value, name))
        if type(self.wait_for_resources) is not bool:
            raise TypeError("wait_for_resources must be boolean")
        object.__setattr__(self, "labels", organization(self.name, self.labels))
