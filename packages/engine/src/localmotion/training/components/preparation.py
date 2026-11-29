"""Installed CPU preset and input-geometry functions, independent of model code."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from localmotion.parallelism import Parallelism
from localmotion_client import BatchConfig, Preparation
from localmotion_client.preparation import BuildCase
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.inputs import InputSchema

from .contracts import versioned_id
from .samples import RepresentativePattern

if TYPE_CHECKING:
    from localmotion_client.inputs.shapes import BufferShape
    from localmotion_client.inputs.validation import Path

    from .registry import ResolvedModel


@dataclass(frozen=True)
class PreparationContext:
    model: ResolvedModel
    schema: InputSchema
    batches: tuple[BatchConfig, ...]
    parallelism: Parallelism
    requested: Preparation = field(default_factory=Preparation)

    def __post_init__(self) -> None:
        batches = tuple(self.batches)
        if not batches or any(not isinstance(batch, BatchConfig) for batch in batches):
            raise ValueError("preparation context requires declared batch options")
        if not isinstance(self.schema, InputSchema) or not isinstance(
            self.parallelism, Parallelism
        ):
            raise TypeError(
                "preparation context requires a schema and generic parallelism"
            )
        object.__setattr__(self, "batches", batches)


@dataclass(frozen=True)
class PreparationComponent:
    """Only descriptions/geometry; functions never construct models or reserve GPUs.

    ``buffers`` returns one physical template per logical input partition for a
    requested build case. Variable units and coupled-field geometry belong
    to the installed component, not to a model-name branch in the engine.
    """

    id: str
    defaults: Callable[[PreparationContext], Preparation]
    buffers: Callable[
        [PreparationContext, int, Sequence[Path], BuildCase], Sequence[BufferShape]
    ]
    representative: (
        Callable[[PreparationContext, int, BufferShape], RepresentativePattern] | None
    ) = None

    def __post_init__(self) -> None:
        versioned_id(self.id)
        if not callable(self.defaults) or not callable(self.buffers):
            raise TypeError("preparation component requires CPU functions")
        if self.representative is not None and not callable(self.representative):
            raise TypeError("representative description must be callable")


@dataclass(frozen=True)
class ResolvedPreparationComponent:
    component: PreparationComponent
    source: ComponentSource
