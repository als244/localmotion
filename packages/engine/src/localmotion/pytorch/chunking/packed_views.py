"""Recreate redundant slice inputs from a packed tensor at a region cut."""

import operator

import torch
from torch.fx import GraphModule, Node

aten = torch.ops.aten
_SPLITS = {aten.split.Tensor, aten.split_with_sizes.default}
_VIEWS = {
    *_SPLITS,
    aten.slice.Tensor,
    aten.view.default,
    aten.t.default,
    aten.transpose.int,
    aten.permute.default,
    aten.squeeze.dim,
    aten.unsqueeze.default,
}
_PRODUCTS = {aten.mm.default, aten.bmm.default, aten.addmm.default}
# These functional operators own a fresh result. Never infer ownership from
# the storage addresses of sample inputs or a schema that merely permits aliasing.
_FRESH = {
    *_PRODUCTS,
    aten.add.Tensor,
    aten.sub.Tensor,
    aten.mul.Tensor,
    aten.cat.default,
}


def _view(node: Node) -> bool:
    if node.op != "call_function" or len(node.all_input_nodes) != 1:
        return False
    if node.target is operator.getitem:
        return (
            isinstance(node.args[0], Node)
            and node.args[0].target in _SPLITS
            and type(node.args[1]) is int
        )
    return node.target in _VIEWS


def _readonly(root: Node) -> bool:
    """Every alias path must terminate at a layout-independent, fresh product."""
    pending = [root]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for user in current.users:
            if _view(user):
                pending.append(user)
            elif user.target not in _PRODUCTS:
                # Includes mutations, opaque operators and escaped task outputs.
                return False
    return True


def reuse_packed_views(graph: GraphModule, assignments: dict[Node, int]) -> None:
    """Replace a crossing view with its original metadata operations at use.

    The packed tensor must already cross the same cut. Repeating only view
    operations removes both assembly of each slice and its next input clone.
    Run before splitting so normal capture, chunk inference and compilation
    see the actual strides, including for partial final chunks.
    """
    copies: dict[tuple[int, Node], Node] = {}
    for user in tuple(graph.graph.nodes):
        if user.target not in _PRODUCTS:
            continue
        destination = assignments[user]
        for value in user.all_input_nodes:
            source = assignments.get(value)
            if source is None or source == destination:
                continue
            path = []
            root = value
            while assignments.get(root) == source and _view(root):
                path.append(root)
                root = root.all_input_nodes[0]
            if (
                not any(
                    n.target in _SPLITS or n.target is aten.slice.Tensor for n in path
                )
                or assignments.get(root) != source
                or root.target not in _FRESH
                or not any(assignments.get(u) == destination for u in root.users)
                or not _readonly(root)
            ):
                continue
            # The split and its tuple extractions can be shared by many uses.
            parent = root
            with graph.graph.inserting_before(user):
                for node in reversed(path):
                    key = (destination, node)
                    if key not in copies:
                        # Each view has one input, now supplied by its local parent.
                        inputs = {node.all_input_nodes[0]: parent}
                        duplicate = graph.graph.node_copy(node, inputs.__getitem__)
                        assignments[duplicate] = destination
                        copies[key] = duplicate
                    parent = copies[key]
            user.replace_input_with(value, parent)
    if copies:
        graph.graph.lint()
        graph.recompile()
