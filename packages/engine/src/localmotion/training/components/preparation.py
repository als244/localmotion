"""Installed CPU preset and input-geometry functions, independent of model code."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from localmotion.parallelism import Parallelism
from localmotion_client import BatchConfig
from localmotion_client.config.preparation import PresetDefaults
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
    requested: PresetDefaults = field(default_factory=PresetDefaults)
    partition_shares: tuple[float, ...] | None = None
    microbatch_limits: Mapping[str, int] = field(default_factory=dict)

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
        if self.partition_shares is not None:
            shares = tuple(float(s) for s in self.partition_shares)
            if not shares or any(s <= 0 for s in shares):
                raise ValueError("partition_shares must contain positive numbers")
            object.__setattr__(self, "partition_shares", shares)


def scale_microbatch_sizes(
    base_size: int, partitions: int, shares: Sequence[float] | None
) -> tuple[int, ...]:
    """Scale a shared per-partition microbatch size across unequal input shares.

    Preserves the total tokens/records per microbatch step (``base_size *
    partitions``) while apportioning proportionally to ``shares`` via
    largest-remainder rounding, guaranteeing at least 1 unit per partition.
    When ``shares`` is None or uniform, returns ``(base_size,) * partitions``.
    """
    if shares is None:
        return (base_size,) * partitions
    if len(shares) != partitions:
        raise ValueError("partition shares must match input partition count")
    if all(s == shares[0] for s in shares):
        return (base_size,) * partitions
    total = base_size * partitions
    if total < partitions:
        raise ValueError("microbatch size cannot assign at least 1 unit per partition")
    total_share = sum(shares)
    exact = [total * (s / total_share) for s in shares]
    sizes = [max(1, int(q)) for q in exact]
    diff = total - sum(sizes)
    if diff > 0:
        order = sorted(range(partitions), key=lambda i: (-(exact[i] - sizes[i]), i))
        for i in order[:diff]:
            sizes[i] += 1
    elif diff < 0:
        order = sorted(
            (i for i in range(partitions) if sizes[i] > 1),
            key=lambda i: (exact[i] - sizes[i], -i),
        )
        for i in order[:-diff]:
            sizes[i] -= 1
    return tuple(sizes)


@dataclass(frozen=True)
class PreparationComponent:
    """Only descriptions/geometry; functions never construct models or reserve GPUs.

    ``buffers`` returns one physical template per logical input partition for a
    requested build case. Variable units and coupled-field geometry belong
    to the installed component, not to a model-name branch in the engine.
    """

    id: str
    defaults: Callable[[PreparationContext], PresetDefaults]
    buffers: Callable[
        [PreparationContext, int, Sequence[Path], BuildCase], Sequence[BufferShape]
    ]
    representative: (
        Callable[[PreparationContext, int, BufferShape], RepresentativePattern] | None
    ) = None

    default_max_datums: Callable[[PreparationContext, BuildCase], int | None] | None = (
        None
    )
    describe_buffer: (
        Callable[[PreparationContext, int, BufferShape], str | None] | None
    ) = None

    def __post_init__(self) -> None:
        versioned_id(self.id)
        for hook in (self.default_max_datums, self.describe_buffer):
            if hook is not None and not callable(hook):
                raise TypeError("buffer hooks must be callable")
        if not callable(self.defaults) or not callable(self.buffers):
            raise TypeError("preparation component requires CPU functions")
        if self.representative is not None and not callable(self.representative):
            raise TypeError("representative description must be callable")


@dataclass(frozen=True)
class ResolvedPreparationComponent:
    component: PreparationComponent
    source: ComponentSource
