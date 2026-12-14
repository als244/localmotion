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
from localmotion.pytorch.capture.source import set_replay
from localmotion.pytorch.capture.storage import ExplicitMutation
from localmotion.pytorch.capture.torch_deprecations import copy_graph_module
from localmotion.task.inputs import TaskInputRole
from localmotion.task.storage import OutputView, StorageRootKind, TaskStorageContract

from .geometry import ChunkAxis, ChunkTask, Layout
from .output_operators import writable_call, write_result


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
    # pointwise kernel. Other producers need an explicit writable overload.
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


def _owners(storage: TaskStorageContract, outputs: tuple[Layout, ...]) -> set[int]:
    """A dense result can also own views reconstructed from its final storage."""
    excluded = {
        v.root_id
        for v in storage.output_views
        if not isinstance(outputs[v.leaf_index], ChunkAxis)
    }
    replacements = {m.replacement_output_leaf for m in storage.mutations}
    excluded.update(
        v.root_id for v in storage.output_views if v.leaf_index in replacements
    )
    return {
        v.leaf_index
        for v in storage.output_views
        if v.root_id not in excluded
        and storage.roots[v.root_id].kind is StorageRootKind.FRESH
        and v.offset_bytes == 0
        and v.span_bytes == storage.roots[v.root_id].minimum_span_bytes
        and _dense(v)
        and all(
            u.dtype == v.dtype for u in storage.output_views if u.root_id == v.root_id
        )
    }


def destination_leaves(
    storage: TaskStorageContract,
    outputs: tuple[Layout, ...],
    full: Sequence[object],
    size: int,
    children: Sequence[tuple[int, GraphArtifact]],
    operators: dict[str, str],
) -> tuple[int, ...]:
    """Require the same safe result in the first, accumulating and tail calls."""
    devices = {}
    independent = _independent(storage)
    for leaf in _owners(storage, outputs):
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
        eligible.intersection_update(_owners(contract, outputs))
        nodes = {n.name: n for n in child.graph_module.graph.nodes}
        # Replacing a producer can expose its destination offset to readers.
        relative = not any(
            "as_strided" in str(n.target) or "storage_offset" in str(n.target)
            for n in nodes.values()
        )
        results, _ = tree_flatten(
            next(n for n in nodes.values() if n.op == "output").args[0]
        )
        ordinary = independent & _independent(contract)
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
            if devices[leaf] != device:
                eligible.remove(leaf)
            elif relative and writable_call(results[leaf], operators) is not None:
                continue
            elif leaf not in ordinary or producer is None or not _fusible(producer):
                eligible.remove(leaf)
    # Multiple equivalent views may cover a whole root. Pass it only once.
    selected: dict[int, int] = {}
    for view in storage.output_views:
        if view.leaf_index in eligible:
            selected.setdefault(view.root_id, view.leaf_index)
    return tuple(sorted(selected.values()))


def with_destinations(
    child: GraphArtifact, leaves: tuple[int, ...], operators: dict[str, str]
) -> GraphArtifact:
    """Keep the result tree and append private destination inputs after any priors."""
    module = copy_graph_module(child.graph_module)
    graph = module.graph
    output = next(n for n in graph.nodes if n.op == "output")
    body = next(n for n in graph.nodes if n.op != "placeholder")
    names = {n.target for n in graph.nodes if n.op == "placeholder"}
    buffers = []
    destinations = {}
    values, spec = tree_flatten(output.args[0])
    for leaf in leaves:
        example = values[leaf].meta["val"]
        buffer = example.new_empty(example.shape)
        buffers.append(buffer)
        name = f"localmotion_chunk_output_{leaf}"
        while name in names:
            name += "_"
        with graph.inserting_before(body):
            dest = graph.placeholder(name)
            _record_value(dest, buffer)
            destinations[leaf] = dest
    for leaf, dest in destinations.items():
        call = writable_call(values[leaf], operators)
        if call is not None:
            write_result(*call, dest)
        else:
            with graph.inserting_before(output):
                write = graph.call_function(
                    torch.ops.aten.copy_.default, (dest, values[leaf])
                )
                _record_value(write, dest.meta["val"])
                if child.kind == "backward":
                    set_replay(write, False)
            values[leaf] = write
            output.args = (tree_unflatten(values, spec),)
        # A rewritten auxiliary result may itself be a public output.
        values, _ = tree_flatten(output.args[0])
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


def _dense(view: OutputView) -> bool:
    stride = 1
    for n, s in reversed(tuple(zip(view.shape, view.stride, strict=True))):
        if not n or (n > 1 and s != stride):
            return False
        stride *= n
    return True


def nested_destinations(
    task: ChunkTask, children: Sequence[tuple[int, GraphArtifact]]
) -> tuple[int, ...]:
    """Forward disjoint outer slices to the inner loop that owns each result.

    A produced slot must flow straight to one output. Another consumer could
    observe the parent storage offset, so keep its independent allocation.
    Require the same contract in creator, accumulator and tail specializations.
    """
    if task.rows <= task.size:
        return ()
    independent = _independent(task.storage_contract)
    candidates = {}
    for view in task.storage_contract.output_views:
        i = view.leaf_index
        axis = task.outputs[i]
        if (
            i in independent
            and isinstance(axis, ChunkAxis)
            and math.prod(view.shape[: axis.dim]) * axis.before == 1
            and _dense(view)
            and view.span_bytes // task.rows * task.size % 16 == 0
        ):
            candidates[i] = (view, axis)
    for size, child in children:
        regions = child.regions
        if regions is None or not candidates:
            return ()
        instructions = regions.identity["regions"]
        consumed = {slot for ins in instructions for slot in ins["inputs"]}
        outputs = regions.identity["outputs"]
        slots = {
            binding["slot"]: i
            for i, binding in enumerate(outputs)
            if "slot" in binding and binding["slot"] not in consumed
        }
        outer = {v.leaf_index: v for v in regions.storage_contract.output_views}
        eligible = _independent(regions.storage_contract)
        matched = set()
        for ins, producer in zip(instructions, regions.children, strict=True):
            inner = producer.chunking
            if inner is None:
                continue
            if ins["boundary"]["storage"] != inner.storage_contract.to_dict():
                continue
            owned = _independent(inner.storage_contract)
            for v in inner.storage_contract.output_views:
                j = v.leaf_index
                if inner.rows <= inner.size and j not in inner.identity.get(
                    "destination_leaves", ()
                ):
                    continue
                leaf = slots.get(ins["outputs"][j])
                if leaf not in candidates or leaf not in eligible or j not in owned:
                    continue
                parent, axis = candidates[leaf]
                boundary = outer[leaf]
                if (
                    isinstance(inner.outputs[j], ChunkAxis)
                    and v.shape == boundary.shape == axis.shape(parent.shape, size)
                    and v.dtype == boundary.dtype == parent.dtype
                    and v.stride == boundary.stride
                    and _dense(v)
                ):
                    matched.add(leaf)
        candidates = {i: v for i, v in candidates.items() if i in matched}
    return tuple(sorted(candidates))
