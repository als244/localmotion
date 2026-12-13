"""Give eligible chunk producers a writable slice of a fresh parent result."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import torch
from torch.fx import Node
from torch.utils._pytree import tree_flatten, tree_unflatten

from localmotion.pytorch.capture.artifacts import GraphArtifact, TaskInputProvenance
from localmotion.pytorch.capture.gradients.nodes import _record_value
from localmotion.pytorch.capture.storage import ExplicitMutation
from localmotion.pytorch.capture.torch_deprecations import copy_graph_module
from localmotion.task.inputs import TaskInputRole
from localmotion.task.storage import StorageRootKind, TaskStorageContract

from .geometry import ChunkAxis, Layout


def _independent(storage: TaskStorageContract) -> set[int]:
    uses = Counter(v.root_id for v in storage.output_views)
    replacements = {m.replacement_output_leaf for m in storage.mutations}
    return {
        v.leaf_index
        for v in storage.output_views
        if storage.roots[v.root_id].kind is StorageRootKind.FRESH
        and uses[v.root_id] == 1
        and v.leaf_index not in replacements
        and v.offset_bytes == 0
        and v.span_bytes == storage.roots[v.root_id].minimum_span_bytes
    }


def _fusible(node: Node) -> bool:
    # A copy into an input can become the final store of an Inductor
    # pointwise kernel. Opaque operators and GEMMs still own their outputs.
    target = node.target
    if (
        not isinstance(target, torch._ops.OpOverload)
        or target.namespace not in ("aten", "prims")
        or node.is_impure(impure_random=True)
    ):
        return False
    return torch.Tag.pointwise in target.tags or target in (
        torch.ops.aten._to_copy.default,
        torch.ops.aten.slice_backward.default,
        torch.ops.aten.select_backward.default,
        torch.ops.prims.convert_element_type.default,
    )


def destination_leaves(
    storage: TaskStorageContract,
    outputs: tuple[Layout, ...],
    full: Sequence[object],
    size: int,
    children: Sequence[tuple[int, GraphArtifact]],
) -> tuple[int, ...]:
    """Require the same safe result in the first, accumulating and tail calls."""
    devices = {}
    for leaf in _independent(storage):
        axis, value = outputs[leaf], full[leaf]
        if not isinstance(axis, ChunkAxis) or not isinstance(value, torch.Tensor):
            continue
        # A single dense interval per slice, with every start aligned like
        # the example destination. Never reshape a strided slice into a copy.
        if not value.is_contiguous() or value.is_conj() or value.is_neg():
            continue
        intervals = math.prod(value.shape[: axis.dim]) * axis.before
        elements = math.prod(axis.shape(tuple(value.shape), size))
        if intervals == 1 and elements and elements * value.element_size() % 16 == 0:
            devices[leaf] = value.device
    eligible = set(devices)
    for _, child in children:
        if not eligible:
            break
        contract = child.storage_contract
        eligible.intersection_update(_independent(contract))
        nodes = {n.name: n for n in child.graph_module.graph.nodes}
        device = next(
            (
                t.device
                for t in child.example_arguments
                if isinstance(t, torch.Tensor) and t.device.type != "cpu"
            ),
            torch.device("cpu"),
        )
        for view in contract.output_views:
            leaf = view.leaf_index
            if leaf not in eligible:
                continue
            producer = nodes.get(contract.roots[view.root_id].producer_node)
            if producer is None or not _fusible(producer) or devices[leaf] != device:
                eligible.remove(leaf)
    return tuple(sorted(eligible))


def with_destinations(child: GraphArtifact, leaves: tuple[int, ...]) -> GraphArtifact:
    """Keep the result tree and append private destination inputs after any priors."""
    module = copy_graph_module(child.graph_module)
    graph = module.graph
    output = next(n for n in graph.nodes if n.op == "output")
    values, spec = tree_flatten(output.args[0])
    body = next(n for n in graph.nodes if n.op != "placeholder")
    names = {n.target for n in graph.nodes if n.op == "placeholder"}
    buffers = []
    for leaf in leaves:
        value = values[leaf]
        example = value.meta["val"]
        buffer = example.new_empty(example.shape)
        buffers.append(buffer)
        name = f"localmotion_chunk_output_{leaf}"
        while name in names:
            name += "_"
        with graph.inserting_before(body):
            dest = graph.placeholder(name)
            _record_value(dest, buffer)
        with graph.inserting_before(output):
            write = graph.call_function(torch.ops.aten.copy_.default, (dest, value))
            _record_value(write, buffer)
        values[leaf] = write
    output.args = (tree_unflatten(values, spec),)
    graph.lint()
    module.recompile()
    return GraphArtifact.capture(
        kind=child.kind,
        graph_module=module,
        example_inputs=(*child.example_arguments, *buffers),
        input_provenance=(
            *child.input_provenance,
            *(TaskInputProvenance(TaskInputRole.ANONYMOUS) for _ in buffers),
        ),
        explicit_mutations=tuple(
            ExplicitMutation(
                m.input_position, m.replacement_output_leaf, m.argument_name
            )
            for m in child.storage_contract.mutations
            if m.replacement_output_leaf is not None
        ),
    )
