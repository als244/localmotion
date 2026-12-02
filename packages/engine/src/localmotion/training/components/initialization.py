"""Installed CPU initialization descriptions and bounded worker loader ownership."""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from localmotion.parallelism import Parallelism
from localmotion_client import Model, Weights
from localmotion_client._records import integer, names, text
from localmotion_client.protocol.requests import identifier

if TYPE_CHECKING:
    import torch

    from localmotion.artifacts.tensors import TensorChunk


@dataclass(frozen=True)
class InitializationContext:
    model: Model
    weights: Weights
    parallelism: Parallelism
    logical_rank: int
    temporary: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.weights != self.model.initialize:
            raise ValueError("initial weights differ from the resolved model settings")
        integer(self.logical_rank, "initialization rank")
        if self.logical_rank >= self.parallelism.world_size:
            raise ValueError("initialization rank is outside the prepared placement")
        if self.weights.kind == "artifact":
            identifier(self.weights.reference, "weights artifact ID")
        if self.weights.kind == "pretrained" and self.weights.revision is None:
            raise ValueError("pretrained initialization requires a pinned revision")
        if self.temporary is not None:
            selected = names(self.temporary, "temporary tensor names")
            if not selected:
                raise ValueError("temporary initialization requires tensor names")
            object.__setattr__(self, "temporary", selected)


@dataclass(frozen=True)
class InitializationRuntime:
    """Worker-only access to explicit cache storage and owner-granted artifacts.

    The resolver checks ownership and immutable content before returning a local
    path. A request's artifact ID is never interpreted directly as a file path.
    ``cache_root`` is private to the worker group and removed after its workers
    stop. Writes must fit the loader's declared disk allowance. Neither this
    context nor an open loader enters a saved Plan or wire record.
    """

    cache_root: Path
    artifact: Callable[[str], Path]
    disk_bytes: int = 0

    def __post_init__(self) -> None:
        integer(self.disk_bytes, "runtime initialization disk bytes")


class TensorInitializer(Protocol):
    def __call__(self, request: "TensorChunk", destination: "torch.Tensor") -> None: ...


@dataclass(frozen=True)
class ModelInitialization:
    """Source-pinned maximum host footprint, separate from admitted model pools.

    ``peak_bytes`` includes retained loader state, all temporary CPU work and the
    maximum destination chunk. ``open`` runs only after reserving that bound.
    ``disk_bytes`` bounds downloaded/extracted files in the private cache,
    including incomplete transfers. Its reservation lasts until worker cleanup,
    so later frozen-base restores may reuse those files.
    Installed components own initialization semantics; generic routing never
    guesses distributions, parameter names, missing buffers or weight formats.

    ``local_copies`` maps a destination tensor to an earlier tensor whose stored
    values, cast to the destination dtype, exactly match this initializer. Workers
    use the loader for any shard the source does not cover.
    """

    peak_bytes: int
    chunk_bytes: int
    open: Callable[[InitializationRuntime], AbstractContextManager[TensorInitializer]]
    disk_bytes: int = 0
    local_copies: Mapping[str, str] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        integer(self.peak_bytes, "initialization peak bytes", minimum=1)
        integer(self.chunk_bytes, "initialization chunk bytes", minimum=1)
        integer(self.disk_bytes, "initialization disk bytes")
        if self.chunk_bytes > self.peak_bytes:
            raise ValueError("initialization peak must include its maximum chunk")
        if not callable(self.open):
            raise TypeError("initialization open must be an installed loader factory")
        if not isinstance(self.local_copies, Mapping):
            raise TypeError("local_copies must map destination names to source names")
        copies = {
            text(target, "initialization destination"): text(
                source, "initialization source"
            )
            for target, source in self.local_copies.items()
        }
        object.__setattr__(self, "local_copies", MappingProxyType(copies))
