"""Replace an explicit-result dispatcher call with its writable overload."""

from __future__ import annotations

import operator
from collections.abc import Mapping

import torch
from torch.fx import Node

from localmotion.errors import CaptureError
from localmotion.pytorch.capture.gradients.nodes import _record_value
from localmotion.pytorch.capture.source import replay_of, set_replay
from localmotion.pytorch.operations import MATMUL_INTO


def writable_call(value: Node, operators: Mapping[str, str]) -> tuple[Node, str] | None:
    """Follow only dense whole-result views to a certified first output."""
    node = value
    while node.target in (
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
    ):
        source = node.args[0]
        if not isinstance(source, Node):
            return None
        node = source
    if node.target is operator.getitem:
        source = node.args[0]
        if (
            not isinstance(source, Node)
            or node.args[1] != 0
            or not isinstance(source.meta.get("val"), tuple)
            or len(source.meta["val"]) != 2
            or any(
                user.target is not operator.getitem or user.args[1] not in (0, 1)
                for user in source.users
            )
        ):
            return None
    else:
        source = node
    name = operators.get(str(source.target))
    if source.target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
        # Preserve dtype-changing products, non-strided inputs and other
        # overloads. A plain product needs neither a prior nor a zero fill.
        if source.kwargs or len(source.args) != 2:
            return None
        result = source.meta["val"]
        if not all(
            isinstance(arg, Node)
            and isinstance(t := arg.meta.get("val"), torch.Tensor)
            and t.layout == torch.strided
            and t.dtype == result.dtype
            for arg in source.args
        ):
            return None
        name = str(MATMUL_INTO)
    if (
        not name
        or not isinstance(source.target, torch._ops.OpOverload)
        or source.is_impure(impure_random=True)
    ):
        return None
    result = node.meta.get("val")
    if not isinstance(result, torch.Tensor) or not result.is_contiguous():
        return None
    return source, name


def write_result(call: Node, name: str, dest: Node) -> None:
    """Keep all internal readers and the optional auxiliary result in SSA order."""
    namespace, packet, overload = name.split(".")
    target = getattr(getattr(getattr(torch.ops, namespace), packet), overload)
    schema = target._schema
    args = schema.arguments
    returns = schema.returns
    assert isinstance(call.target, torch._ops.OpOverload)
    original = call.target._schema
    if (
        len(args) != len(original.arguments) + 1
        or args[0].alias_info is None
        or not args[0].alias_info.is_write
        or any(a.alias_info is not None for a in [*args[1:], *returns])
        or [a.type for a in args[1:]] != [a.type for a in original.arguments]
        or [a.type for a in returns] != [a.type for a in original.returns[1:]]
    ):
        raise CaptureError(
            f"invalid writable destination schema for {call.target}: {schema}"
        )
    graph = call.graph
    example = call.meta["val"]
    pair = isinstance(example, tuple)
    first = example[0] if pair else example
    with graph.inserting_before(call):
        arg = dest
        value = dest.meta["val"]
        if first.shape != value.shape:
            arg = graph.call_function(
                torch.ops.aten.view.default, (dest, list(first.shape))
            )
            _record_value(arg, value.view(first.shape))
        result = graph.call_function(target, (arg, *call.args), dict(call.kwargs))
        if (replay := replay_of(call)) is not None:
            set_replay(result, replay)
        if pair:
            _record_value(result, example[1])
        else:
            result.meta["val"] = None
    if pair:
        for user in list(call.users):
            user.replace_all_uses_with(result if user.args[1] else arg)
            graph.erase_node(user)
    else:
        call.replace_all_uses_with(arg)
    graph.erase_node(call)
