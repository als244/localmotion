"""Named persistent tensors and bounded initialization/export, outside execution."""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from localmotion.artifacts.examples import input_groups, single_forward
from localmotion.artifacts.state_inventory import stored_gradients
from localmotion.artifacts.tensors import TensorChunk as TensorChunk
from localmotion.artifacts.tensors import registration_name
from localmotion.checkpoint.file_ranges import CheckpointRanges, fill_file_ranges

from .initialization import fill_default
from .storage import dtype_of
from .tensor_layout import TensorLayout

if TYPE_CHECKING:
    from .storage import Storage


def tensor_entries(
    state: TensorLayout,
) -> Iterator[tuple[str, str, Mapping[str, Any] | None]]:
    bindings = state.plan.program.bindings
    for item in bindings["registrations"]:
        yield registration_name(item), item["object_id"], None
    optimizer_bindings = bindings.get("optimizer_bindings", ())
    mastered = {
        item["parameter_name"]
        for item in optimizer_bindings
        if item["role"] == "compute_copy"
    }
    for item in optimizer_bindings:
        if item["role"] == "parameter" and item["name"] in mastered:
            yield (
                "master." + item["name"],
                item["object_id"],
                item.get("initialization"),
            )
        if (
            item["role"] not in {"parameter", "gradient"}
            and item["object_id"] is not None
        ):
            yield item["name"], item["object_id"], item.get("initialization")
    for item in stored_gradients(state.plan.program):
        yield "gradient." + item["parameter_name"], item["gradient_object_id"], None
    for item in bindings.get("fixed_inputs", ()):
        yield (
            "fixed." + item["object_id"],
            item["object_id"],
            {
                "kind": "constant",
                "value": item["fill"],
            },
        )
    for index, slots in enumerate(input_groups(bindings)):
        sources = (
            bindings["example_root_sources"][index]
            if "example_root_sources" in bindings
            else bindings["root_sources"]
        )
        for slot in slots:
            source = sources[slot["leaf_index"]]
            if source["kind"] == "CONSTANT_TENSOR":
                # Lifted names are local to each export. Different examples can
                # use the same name for different values or tensor geometries.
                scope = "" if single_forward(bindings) else f"example_{index}."
                yield (
                    "constant." + scope + source["name"],
                    slot["object_id"],
                    (
                        {"kind": "value", "value": source["value"]}
                        if "value" in source
                        else None
                    ),
                )


def verify_initialization(state: Storage) -> None:
    covered = {state.aliases[object_id] for _, object_id, _ in tensor_entries(state)}
    bindings = state.plan.program.bindings
    for index, slots in enumerate(input_groups(bindings)):
        sources = (
            bindings["example_root_sources"][index]
            if "example_root_sources" in bindings
            else bindings["root_sources"]
        )
        covered.update(
            state.aliases[s["object_id"]]
            for s in slots
            if sources[s["leaf_index"]]["kind"] == "USER_INPUT"
        )
    # The loader writes the canonical shard once. Its local update view
    # becomes initialized only when that same host range has a loader.
    covered |= {
        view
        for view, source in bindings.get("optimizer_spill_sources", {}).items()
        if source in covered and source in state.initial
    }
    # Mapped gradient destinations are zeroed at the first fresh invocation.
    missing = state.initial - covered - set(bindings.get("mapped_gradients", ()))
    if missing:
        raise ValueError(
            f"Plan has initial tensors without a loader binding: {sorted(missing)}"
        )


class OwnedTensor(NamedTuple):
    """One persistent tensor of a Storage and the region this rank owns of it."""

    name: str
    object_id: str
    initializer: Mapping[str, Any] | None
    alias: str
    geometry: Mapping[str, Any]
    dtype: torch.dtype
    capacity: int
    region: Any | None
    offset: int
    length: int
    canonical: bool = False

    def chunk(self, start: int, prefix: str = "") -> TensorChunk:
        """The request for the owned region from ``start``, named with ``prefix``."""
        return TensorChunk(
            self.name if self.canonical else prefix + self.name,
            tuple(self.geometry["shape"]),
            self.dtype,
            self.offset + start,
            self.capacity if self.region is None else self.region.storage_elements,
            tuple(self.geometry["stride"]),
            self.geometry.get("storage_offset", 0),
            self.offset,
            self.length,
        )


def owned_tensors(
    state: TensorLayout, *, skip_shared: bool = False, gradients: bool = False
) -> Iterator[OwnedTensor]:
    """Each persistent tensor of ``state`` once, by its first name, with the
    region this rank owns; a shared alias is left out when asked.

    The gradients an accumulation keeps exist only while it is open, so they
    are no part of the persistent state: ``gradients`` selects them instead.
    """
    visited = set()
    stored = {
        item["gradient_object_id"] for item in stored_gradients(state.plan.program)
    }
    for name, object_id, initializer in tensor_entries(state):
        if (object_id in stored) != gradients:
            continue
        alias = state.aliases[object_id]
        if skip_shared and alias in state.shared_aliases:
            continue
        if alias in visited or not state.sizes[alias]:
            continue
        visited.add(alias)
        if object_id not in state.geometry:
            raise ValueError(f"missing tensor geometry for {name}")
        geometry = state.geometry[object_id]
        dtype = dtype_of(geometry)
        capacity = state.spill_sizes[alias] // dtype.itemsize
        region = state.regions.get(object_id)
        if region is not None and capacity != region.capacity:
            raise ValueError(f"spill lease does not match the declared shard: {name}")
        yield OwnedTensor(
            name,
            object_id,
            initializer,
            alias,
            geometry if region is None else region.geometry,
            dtype,
            capacity,
            region,
            0 if region is None else region.offset,
            capacity if region is None else region.length,
            object_id in state.persistent_objects,
        )


def tensor_descriptors(
    state: TensorLayout,
    *,
    prefix: str = "",
    skip_shared: bool = False,
    gradients: bool = False,
) -> Iterator[TensorChunk]:
    """One chunk spanning each persistent tensor's owned region, named as
    ``visit_tensors`` names it: how a checkpoint describes a tensor, read
    without touching any data. ``gradients`` describes the accumulation's
    gradients instead."""
    for tensor in owned_tensors(state, skip_shared=skip_shared, gradients=gradients):
        yield tensor.chunk(0, prefix)


def _file_targets(
    state: Storage,
    copies: Mapping[str, str],
    skip_shared: bool,
    prefix: str,
    chunk_bytes: int,
) -> Iterator[tuple[str, TensorChunk, int]]:
    for tensor in owned_tensors(state, skip_shared=skip_shared):
        if (
            tensor.alias in state.file_caches
            or tensor.alias not in state.initial
            or not tensor.length
        ):
            continue
        if chunk_bytes < tensor.dtype.itemsize:
            raise ValueError("chunk_bytes must hold at least one tensor element")
        if tensor.initializer and tensor.initializer["kind"] != "external":
            continue
        request = tensor.chunk(0, prefix)
        # A derived master may copy an earlier local weight. Let the existing
        # dependency-ordered pass decide whether its source covers this rank.
        if request.name not in copies:
            yield tensor.alias, request, tensor.length


def visit_tensors(
    state: Storage,
    callback: Callable[[TensorChunk, torch.Tensor], None],
    chunk_bytes: int,
    *,
    initialize: bool,
    restore: bool | Collection[str] = False,
    prefix: str = "",
    skip_shared: bool = False,
    names: Collection[str] | None = None,
    gradients: bool = False,
    local_copies: Mapping[str, str] | None = None,
) -> None:
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    if initialize and names is not None:
        raise ValueError("tensor selection applies only to export, not initialization")
    if initialize and gradients:
        raise ValueError("gradients are produced by a backward, never initialized")
    named = {name: object_id for name, object_id, _ in tensor_entries(state)}
    copies = (local_copies or {}) if initialize and not restore else {}
    sources = set(copies.values())
    ranges: CheckpointRanges | None = getattr(callback, "checkpoint_ranges", None)
    loaded: set[str] = set()
    if initialize and restore is False and callable(ranges) and hasattr(os, "preadv"):
        loaded = fill_file_ranges(
            _file_targets(state, copies, skip_shared, prefix, chunk_bytes),
            ranges,
            state.spill,
            chunk_bytes,
        )
    filled: dict[str, OwnedTensor] = {}
    for tensor in owned_tensors(state, skip_shared=skip_shared, gradients=gradients):
        if names is not None and tensor.chunk(0, prefix).name not in names:
            continue
        if initialize and tensor.alias not in state.initial:
            continue
        if tensor.alias in state.file_caches:
            cache = state.file_caches[tensor.alias]
            spans = (
                ranges(tensor.chunk(0, prefix), tensor.length)
                if initialize and callable(ranges)
                else None
            )
            if spans is not None:
                cache.bind(spans)
            else:
                chunks = cache.initialize if initialize else cache.export
                for start, data in chunks(tensor.dtype, chunk_bytes):
                    callback(tensor.chunk(start, prefix), data)
            continue
        if initialize and tensor.length < tensor.capacity:
            for _, padding in state.spill.chunks(
                tensor.alias,
                dtype=tensor.dtype,
                start=tensor.length,
                chunk_bytes=chunk_bytes,
                read=False,
                write=True,
            ):
                padding.zero_()
        initializer = tensor.initializer
        name = tensor.name if tensor.canonical else prefix + tensor.name
        if tensor.alias in loaded:
            if name in sources:
                filled[name] = tensor
            continue
        source = filled.get(copies.get(name, ""))
        width = chunk_bytes
        if source is not None and _covers_initial_value(source, tensor):
            # Disk-backed spill stages both the source and destination. Their
            # combined size must fit the loader's original chunk allowance.
            elements = chunk_bytes // (tensor.dtype.itemsize + source.dtype.itemsize)
            if state.spill.addressable or elements:
                initializer = {"kind": "parameter", "name": source.name}
                if not state.spill.addressable:
                    width = elements * tensor.dtype.itemsize
        for start, destination in state.spill.chunks(
            tensor.alias,
            dtype=tensor.dtype,
            length=tensor.length,
            chunk_bytes=width,
            read=not initialize,
            write=initialize,
        ):
            request = tensor.chunk(start, prefix)
            restoring = (
                restore if isinstance(restore, bool) else request.name in restore
            )
            if (
                initialize
                and not restoring
                and initializer
                and initializer["kind"] != "external"
            ):
                fill_default(
                    state,
                    tensor.object_id,
                    destination,
                    start,
                    initializer,
                    named,
                )
            else:
                callback(request, destination)
        if name in sources:
            filled[name] = tensor


def _covers_initial_value(source: OwnedTensor, target: OwnedTensor) -> bool:
    """A local copy can supply every element the external loader would fill."""
    return (
        (target.initializer is None or target.initializer["kind"] == "external")
        and source.offset <= target.offset
        and target.offset + target.length <= source.offset + source.length
        and source.geometry["shape"] == target.geometry["shape"]
        and source.geometry["stride"] == target.geometry["stride"]
        and source.geometry.get("storage_offset", 0)
        == target.geometry.get("storage_offset", 0)
    )
