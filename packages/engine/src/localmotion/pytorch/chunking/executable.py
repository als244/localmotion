"""Portable sequential composition of finalized explicit chunk entrypoints."""

from __future__ import annotations

import math
import pickle
from typing import Any

import torch
from torch.utils._pytree import tree_flatten

from .boundary import boundary_values, covered_by_copy, unique_writes
from .geometry import REDUCED, ChunkAxis

MAGIC = b"LOCALMOTION-ROW-COMPOSITION-5\n"


class ChunkedExecutable:
    """Run a bounded chunk loop inside one ordinary task allocation scope."""

    def __init__(
        self,
        metadata: dict[str, Any],
        children: dict[int, Any],
        accumulating_children: dict[int, Any],
    ) -> None:
        self.metadata = metadata
        self.children = children
        self.accumulating_children = accumulating_children
        self.accumulation_leaves = metadata["accumulation_leaves"]
        self.inputs = tuple(
            ChunkAxis(**x) if isinstance(x, dict) else x for x in metadata["inputs"]
        )
        self.outputs = tuple(
            ChunkAxis(**x) if isinstance(x, dict) else x for x in metadata["outputs"]
        )
        self.borrow_slices = metadata.get("borrow_slices", False)
        self.mutated_inputs = {
            item["input_position"] for item in metadata["storage"]["mutations"]
        }
        self.mutated_leaves = {
            item["replacement_output_leaf"] for item in metadata["storage"]["mutations"]
        }
        # Older plans were measured with private assembly allocations even
        # when only an unrelated, unsliced accumulator was updated in place.
        reuse = metadata.get("schema", 0) >= 7
        self.adopt_single = self.borrow_slices and (
            not self.mutated_inputs
            or (
                reuse
                and self.mutated_leaves == {None}
                and all(
                    not isinstance(self.inputs[i], ChunkAxis)
                    for i in self.mutated_inputs
                )
            )
        )
        self.destination_views = {
            view["leaf_index"]: view
            for view in metadata["storage"]["output_views"]
            if view["leaf_index"] in metadata.get("destination_leaves", ())
        }
        self.destination_roots = {v["root_id"] for v in self.destination_views.values()}
        self.covering_leaf = self._covering_leaves() if reuse else {}

    def _covering_leaves(self) -> dict[int, int]:
        """Find fresh roots with multiple sliced outputs to check at run time."""
        storage = self.metadata["storage"]
        groups: dict[int, list[Any]] = {}
        for view in storage["output_views"]:
            if storage["roots"][view["root_id"]]["kind"] == "fresh":
                groups.setdefault(view["root_id"], []).append(view)
        candidates = {}
        for members in groups.values():
            if len(members) < 2 or not all(
                isinstance(self.outputs[v["leaf_index"]], ChunkAxis) for v in members
            ):
                continue
            largest = max(members, key=lambda v: math.prod(v["shape"]))
            for view in members:
                if view is not largest:
                    candidates[view["leaf_index"]] = largest["leaf_index"]
        return candidates

    def serialize(self) -> bytes:
        return MAGIC + pickle.dumps(
            {
                "metadata": self.metadata,
                "children": {
                    size: child.serialize() for size, child in self.children.items()
                },
                "accumulating_children": {
                    size: child.serialize()
                    for size, child in self.accumulating_children.items()
                },
            },
            protocol=5,
        )

    @classmethod
    def deserialize(cls, payload: bytes) -> ChunkedExecutable:
        from localmotion.pytorch.executable import restore_executable

        stored = pickle.loads(payload[len(MAGIC) :])
        return cls(
            stored["metadata"],
            {
                size: restore_executable(code)
                for size, code in stored["children"].items()
            },
            {
                size: restore_executable(code)
                for size, code in stored["accumulating_children"].items()
            },
        )

    def _slice(
        self,
        index: int,
        axis: ChunkAxis,
        value: torch.Tensor,
        rows: int,
        start: int,
        count: int,
    ) -> torch.Tensor:
        part = axis.slice(value, rows, start, count)
        # Compiled children expect dense chunks and vector-aligned pointers.
        # Keep mutations isolated until assembly writes the explicit result.
        if (
            self.borrow_slices
            and index not in self.mutated_inputs
            and part.is_contiguous()
            and part.data_ptr() % 16 == 0
        ):
            return part
        return part.clone(memory_format=torch.preserve_format)

    @torch.no_grad()
    def __call__(
        self,
        *arguments: torch.Tensor,
        _destinations: dict[int, torch.Tensor] | None = None,
    ) -> tuple[Any, ...]:
        metadata = self.metadata
        rows, size = metadata["rows"], metadata["chunk_size"]
        # Reserve only directed results before the first child. Other
        # outputs still use the normal first-call adoption and alias checks.
        destinations = dict(_destinations or {})
        if self.destination_views:
            device = next(
                (x.device for x in arguments if x.device.type != "cpu"),
                torch.device("cpu"),
            )
            for leaf in metadata["destination_leaves"]:
                if leaf in destinations:
                    continue
                view = self.destination_views[leaf]
                destinations[leaf] = torch.empty_strided(
                    view["shape"],
                    view["stride"],
                    dtype=getattr(torch, view["dtype"].removeprefix("torch.")),
                    device="cpu"
                    if view["root_id"] in metadata.get("host_output_roots", ())
                    else device,
                )
        result = None
        for start in range(0, rows, size):
            count = min(size, rows - start)
            # Keep dense permutation order: a captured transpose+view may rely
            # on it even when the logical chunk axis is not the second dimension.
            chunk_inputs = tuple(
                self._slice(index, axis, value, rows, start, count)
                if isinstance(axis, ChunkAxis)
                else torch.zeros_like(value)
                if axis == REDUCED and start != 0
                else value
                for index, (axis, value) in enumerate(
                    zip(self.inputs, arguments, strict=True)
                )
            )
            # Forwarded results may instead be assembled by this loop. Pass
            # only the arguments declared by the compiled child, in ABI order.
            leaves = metadata.get("destination_leaves", ())
            slices = tuple(
                destinations[i]
                .view(rows, -1)
                .narrow(0, start, count)
                .view(self.outputs[i].shape(tuple(destinations[i].shape), count))
                for i in leaves
            )
            if start and self.accumulation_leaves:
                assert result is not None
                child = self.accumulating_children[count]
                chunk_inputs += tuple(result[i] for i in self.accumulation_leaves)
            else:
                child = self.children[count]
            if slices and "child_regions" in metadata:
                values, _ = tree_flatten(
                    child(
                        *chunk_inputs,
                        _destinations=dict(zip(leaves, slices, strict=True)),
                    )
                )
            else:
                values, _ = tree_flatten(child(*chunk_inputs, *slices))
            if self.adopt_single and count == rows:
                # A nested chunk can cover its entire parent. Adopt exact
                # child storage and copy only incompatible boundary layouts.
                return tuple(
                    boundary_values(
                        metadata, arguments, values, destinations=destinations
                    )
                )
            if result is None:
                # A first gradient contribution already owns a full-sized
                # buffer. Adopt it if its exact public storage contract agrees;
                # allocate assembly storage only for sliced outputs.
                result = boundary_values(
                    metadata,
                    arguments,
                    values,
                    destinations=destinations,
                    value_leaves={
                        i
                        for i, axis in enumerate(self.outputs)
                        if not isinstance(axis, ChunkAxis)
                    },
                )
            self._assemble(result, values, start, count)
            # Child results may alias its input copies. Drop both before the
            # next call so the allocator can reuse all chunk-local storage.
            del values, chunk_inputs
        assert result is not None
        return tuple(result)

    def _assemble(
        self, result: list[Any], values: list[Any], start: int, count: int
    ) -> None:
        storage = self.metadata["storage"]
        for view in storage["output_views"]:
            leaf = view["leaf_index"]
            if view["root_id"] in self.destination_roots:
                continue
            destination, value, axis = result[leaf], values[leaf], self.outputs[leaf]
            if start and leaf in self.accumulation_leaves:
                continue
            if storage["roots"][view["root_id"]]["kind"] == "input" and (
                leaf not in self.mutated_leaves or not isinstance(axis, ChunkAxis)
            ):
                continue
            if isinstance(axis, ChunkAxis):
                target = axis.view(destination, self.metadata["rows"]).narrow(
                    axis.dim + 1, start, count
                )
                source = axis.view(value, count)
                other = self.covering_leaf.get(leaf)
                if other is not None:
                    layout = self.outputs[other]
                    whole = layout.view(result[other], self.metadata["rows"]).narrow(
                        layout.dim + 1, start, count
                    )
                    if covered_by_copy(
                        target, source, whole, layout.view(values[other], count)
                    ):
                        continue
                target, source = unique_writes(target, source)
                target.copy_(source)
            elif start and axis == REDUCED:
                target, source = unique_writes(destination, value)
                target.add_(source)
