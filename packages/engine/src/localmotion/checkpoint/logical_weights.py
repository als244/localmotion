"""CPU tensor access for portable weight exports, independent of rank layout."""

import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from localmotion.artifacts.state import StateId
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion_client._records import mapping
from localmotion_client.protocol.checkpoints import WeightsManifest
from localmotion_client.protocol.codec import MAX_METADATA_BYTES, decode
from localmotion_client.protocol.training import ResolvedTraining

from .compatibility import describe_family
from .identity import state_identity
from .mapping import LogicalView
from .preparation import plan_states
from .preparation_files import verified_file
from .redistribution import _source
from .transfer import SourceView, TargetView, transfer_tensor
from .weights_reading import read_weights

type Component = tuple[StateId, Mapping[str, object], list[SourceView]]


class LogicalWeights(Mapping[str, torch.Tensor]):
    """Read one complete tensor on demand, validating coverage and replicas."""

    def __init__(
        self,
        sources: dict[str, list[SourceView]],
        components: tuple[Component, ...] = (),
    ) -> None:
        self._ordinary = sources
        self._components = components

    def with_components(
        self, resolve: Callable[[StateId, Mapping[str, object]], str]
    ) -> "LogicalWeights":
        """Expose encoded leaves only through a workload's explicit layout map."""
        if not self._components:
            return self
        sources = self._ordinary.copy()
        for key, layout, entries in self._components:
            name = resolve(key, layout)
            if name in sources:
                raise ValueError(f"ambiguous export component {name}")
            sources[name] = entries
        return LogicalWeights(sources)

    @property
    def _sources(self) -> dict[str, list[SourceView]]:
        if self._components:
            raise ValueError("encoded weights require a workload export layout")
        return self._ordinary

    def __iter__(self) -> Iterator[str]:
        return iter(self._sources)

    def __len__(self) -> int:
        return len(self._sources)

    def __contains__(self, key: object) -> bool:
        return key in self._sources

    def __getitem__(self, name: str) -> torch.Tensor:
        sources = self._sources[name]
        shape = sources[0].view.shape
        out = torch.empty(shape, dtype=sources[0].chunk.dtype, device="cpu")
        view = LogicalView(
            shape,
            shape,
            (0,) * len(shape),
            tuple(out.stride()),
            0,
            out.numel(),
            0,
            out.numel(),
        )

        def write(offset: int, values: torch.Tensor) -> None:
            out.view(-1).narrow(0, offset, values.numel()).copy_(values)

        transfer_tensor(
            sources, [TargetView(view, out.dtype, write)], scratch_bytes=8 << 20
        )
        return out


@contextmanager
def logical_weights(
    directory: Path,
) -> Iterator[tuple[ResolvedTraining, WeightsManifest, LogicalWeights]]:
    """Hold verified source files open only while consuming the mapping."""
    with (directory / "manifest.json").open("rb") as stream:
        manifest = decode(stream.read(MAX_METADATA_BYTES + 1))
    if not isinstance(manifest, WeightsManifest):
        raise ValueError("expected a downloaded LocalMotion weights export")
    saved = manifest.info
    if saved.byteorder != sys.byteorder:
        raise ValueError("weight byte order differs from this host")
    with verified_file(
        saved.configuration, directory / "configuration.json"
    ) as config_file:
        config = decode(config_file.read(MAX_METADATA_BYTES + 1))
    if not isinstance(config, ResolvedTraining):
        raise ValueError("expected a resolved training configuration")
    with verified_file(saved.plans, directory / "plans.lm") as plan_file:
        states = plan_states(TrainingBundle.load(plan_file).plans)
    family = describe_family(states, roles=("parameter", "buffer"))
    with ExitStack() as stack:
        readers = []
        for state, rank in zip(states, manifest.ranks, strict=True):
            if state_identity(state) != rank.state_sha256:
                raise ValueError(
                    "weights source Plans differ from saved rank ownership"
                )
            path = directory / "ranks" / f"rank-{rank.rank:05d}.lm"
            archive = stack.enter_context(verified_file(rank.archive, path))
            reader = stack.enter_context(
                read_weights(
                    state,
                    archive,
                    chunk_bytes=4 << 20,
                    frozen_state_id=saved.frozen_state_id,
                )
            )
            if reader.manifest["weights"] != saved.weights or mapping(
                reader.manifest["metadata"], "weights metadata"
            ) != mapping(saved.rank_metadata(), "export provenance"):
                raise ValueError("weights rank differs from its export generation")
            readers.append(reader)
        sources = {}
        components: list[Component] = []
        for key, entries in family.tensors.items():
            selected = [
                v for entry in entries if (v := _source(entry, readers)) is not None
            ]
            if not selected:
                continue
            if key.component_path:
                layout = entries[0].tensor.tensor.ownership.get("component_layout")
                if not layout:
                    raise ValueError(f"missing export component layout for {key}")
                components.append((key, layout, selected))
            elif key.name in sources:
                raise ValueError(f"ambiguous export state {key}")
            else:
                sources[key.name] = selected
        yield config, manifest, LogicalWeights(sources, tuple(components))
