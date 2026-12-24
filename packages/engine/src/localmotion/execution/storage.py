"""Metadata-only CUDA views and bounded access to persistent spill storage."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

import torch

from localmotion.artifacts.plan import Plan
from localmotion.ir import MemoryLocation
from localmotion.parallelism.views import owned_view_offsets
from localmotion.runtime.plan.bridge import RuntimeBridge

from .file_cache import FileRowCache
from .host_values import HostValues
from .spill import SpillStorage
from .tensor_layout import TensorLayout
from .views import StorageViews


def dtype_of(geometry: Mapping[str, Any]) -> torch.dtype:
    return cast(torch.dtype, getattr(torch, geometry["dtype"].removeprefix("torch.")))


class Storage(TensorLayout):
    def __init__(
        self,
        plan: Plan,
        bridge: RuntimeBridge,
        device: torch.device,
        *,
        shared_sources: Mapping[str, tuple[Storage, str]] | None = None,
        extra_initial: Iterable[str] = (),
        shareable_aliases: Iterable[str] = (),
        logical_rank: int | None = None,
        transfer_descriptors: Mapping[str, int] | None = None,
    ):
        if logical_rank is None:
            if (
                plan.program.parallelism is not None
                and plan.program.parallelism.world_size > 1
            ):
                raise ValueError(
                    "distributed storage requires an explicit logical_rank"
                )
            logical_rank = 0
        sources = dict(shared_sources or {})
        super().__init__(plan, logical_rank=logical_rank, shared_aliases=sources)
        self.bridge, self.device = bridge, device
        # TensorLayout describes logical checkpoint ranges. The runtime
        # leases only the bounded cache for an SSD table.
        cache_bytes = {
            a.alias_group_id: a.mapped_cache_bytes
            for a in plan.program.alias_groups
            if a.mapped_cache_bytes is not None
        }
        self.spill = SpillStorage(bridge, {**self.spill_sizes, **cache_bytes})
        self.file_caches: dict[str, FileRowCache] = {}
        prefetch = set(plan.program.bindings.get("mapped_prefetch", ()))
        width = plan.program.bindings.get("mapped_prefetch_width", 1)
        self.caches_by_pointer: dict[int, FileRowCache] = {}
        self.mapped = {
            a.alias_group_id: a.mapped_backing
            for a in plan.program.alias_groups
            if a.mapped_backing
        }
        for alias, (source, key) in sources.items():
            if self.mapped.get(alias) != source.mapped.get(key):
                raise ValueError(
                    f"shared alias {alias} has different mapped placements across Plans"
                )
        self.owned_byte_offsets = owned_view_offsets(
            plan.program, logical_rank, in_bytes=True
        )
        self.owners: StorageViews = StorageViews(
            {alias: (source.owners, key) for alias, (source, key) in sources.items()}
        )
        borrowed = {}
        for alias, (source, key) in sources.items():
            registered = source.bridge.objects.registered_runtime_objects()
            if key in registered:
                borrowed[alias] = registered[key]
        if borrowed:
            bridge.objects.borrow(borrowed)
        self.outputs: dict[str, torch.Tensor] = {}
        self.host_values = HostValues(plan)
        self.initial = (
            {r.alias_group_id for r in plan.schedule.initial_residency}
            | set(extra_initial)
            | set(plan.program.bindings.get("mapped_initial", ()))
        )
        if any(
            r.location is not MemoryLocation.SPILL
            for r in plan.schedule.initial_residency
        ):
            raise NotImplementedError("saved Executor requires initial spill residency")
        retain = {
            a.alias_group_id: a.retain_spill_copy for a in plan.program.alias_groups
        }
        self.spill.aligned_aliases = set(self.mapped)
        views = plan.program.bindings.get("optimizer_spill_sources", {})
        for alias in self.initial - bridge.objects.registered_aliases() - views.keys():
            bridge.objects.reserve_spill(
                alias,
                retain_spill_copy=retain[alias],
                transfer_address=(transfer_descriptors or {}).get(alias, 0),
            )
        for alias, source_alias in views.items():
            bridge.objects.bind_spill_view(alias, source_alias)
        for alias, descriptor in (transfer_descriptors or {}).items():
            # Gradients can be first produced by backward. Register their
            # transfer behavior without inventing an initial spill value.
            bridge.objects.register_placeholder(
                alias, transfer_address=descriptor, retain_spill_copy=retain[alias]
            )
        for alias in shareable_aliases:
            bridge.objects.register_placeholder(
                alias,
                retain_spill_copy=retain[alias],
                transfer_address=(transfer_descriptors or {}).get(alias, 0),
            )

        if self.mapped:
            from localmotion.pytorch.mapped import device_view

            for alias in self.mapped:
                if self.sizes[alias] == 0:
                    self.owners[alias] = torch.empty(
                        0, device=self.device, dtype=torch.uint8
                    )
                    continue
                if not self.spill.addressable:
                    raise ValueError(
                        "host-mapped parameters require a local pinned host spill pool"
                    )
                if alias in sources:
                    if alias in cache_bytes:
                        source, key = sources[alias]
                        if cache_bytes[alias] != source.spill.sizes[key] or (
                            (width if alias in prefetch else 0)
                            != source.file_caches[key].width
                        ):
                            raise ValueError(
                                "shared SSD parameter has differing cache sizes"
                            )
                        self.file_caches[alias] = source.file_caches[key]
                    continue
                with self.spill.buffer(alias, 0, self.spill.sizes[alias]) as host:
                    self.owners[alias] = device_view(host, self.device)
                    if alias in cache_bytes:
                        geometry = next(
                            self.geometry[row["object_id"]]
                            for row in plan.program.bindings["registrations"]
                            if self.aliases[row["object_id"]] == alias
                        )
                        self.file_caches[alias] = FileRowCache(
                            host,
                            tuple(geometry["shape"]),
                            dtype_of(geometry),
                            double_buffer=alias in prefetch,
                            prefetch_width=width,
                        )
            self.caches_by_pointer = {
                self.owners[alias].data_ptr(): cache
                for alias, cache in self.file_caches.items()
            }

    def owner(self, alias: str) -> torch.Tensor:
        if alias not in self.owners:
            self.owners[alias] = torch.ops.localmotion._make_unbacked_cuda_storage(
                torch.empty(0, device=self.device), self.sizes[alias]
            )
        return self.owners[alias]

    def argument(self, object_id: str, geometry: Mapping[str, Any]) -> torch.Tensor:
        if geometry["device_type"] == "cpu":
            return self.host_values.get(object_id)
        dtype = dtype_of(geometry)
        offset, remainder = divmod(
            self.owned_byte_offsets.get(object_id, 0), dtype.itemsize
        )
        if remainder:
            raise ValueError(f"{object_id}: owned byte offset is unaligned for {dtype}")
        alias = self.aliases[object_id]
        if self.file_caches and alias in self.file_caches:
            cache = self.file_caches[alias]
            if (
                offset
                or geometry.get("storage_offset", 0)
                or tuple(geometry["shape"])
                != (cache.capacity, cache.row_bytes // dtype.itemsize)
                or tuple(geometry["stride"]) != (geometry["shape"][1], 1)
            ):
                raise ValueError("invalid SSD task input geometry")
        return torch.empty(0, dtype=dtype, device=self.device).set_(
            self.owner(alias).untyped_storage(),
            geometry.get("storage_offset", 0) + offset,
            geometry["shape"],
            geometry["stride"],
        )

    def clear_views(self) -> None:
        self.file_caches.clear()
        self.caches_by_pointer.clear()
        self.outputs.clear()
        self.host_values.values.clear()
        self.owners.local.clear()
