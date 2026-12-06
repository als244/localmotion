"""Immutable bindings exchanged by forward-lowering phases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from localmotion.build.lowering.registration import RegistrationBinding
from localmotion.ir import TaskSpec
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.capture.storage import TaskStorageContract
from localmotion.pytorch.representations import RootInputKey
from localmotion.task.entrypoints import TaskEntrypoint
from localmotion.task.geometry import TaskStorageGeometry
from localmotion.task.slots import ObjectSlot

from ..objects import ObjectCatalog


@dataclass(frozen=True, slots=True)
class ForwardObjects:
    catalog: ObjectCatalog
    registrations: tuple[RegistrationBinding, ...]
    root_input_slots: tuple[ObjectSlot, ...]
    root_objects: dict[RootInputKey, str]


@dataclass(frozen=True, slots=True)
class ForwardTaskGeometry:
    contracts: tuple[TaskStorageContract, ...]
    layouts: tuple[TaskStorageGeometry, ...]
    measurement_ids: tuple[str, ...]
    control_measurement_id: str


@dataclass(frozen=True, slots=True)
class ForwardTaskGraph:
    tasks: tuple[TaskSpec, ...]
    entrypoints: tuple[TaskEntrypoint, ...]
    #: What to call for each task. The entrypoint is neutral; this is not.
    executables: Mapping[str, GraphArtifact]
    produced_aliases: frozenset[str]
    # One entry per public pytree leaf; literals have no storage object.
    public_outputs: tuple[str | None, ...]
