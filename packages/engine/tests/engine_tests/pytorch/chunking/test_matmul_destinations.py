"""Explicit dense products can fill disjoint output slices without accumulation."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_axis_vjp import executable
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.chunking import AxisChunks, ChunkAxis
from localmotion.pytorch.chunking.transform import chunk_artifact
from localmotion.pytorch.operations import MATMUL_INTO


def projection(x, weight):
    return (x @ weight.T,)


def batch(x, weight):
    return (torch.bmm(x, weight),)


def build(fn, args):
    axes = {0: 0, 1: 0} if fn is batch else {0: 0}
    task = GraphArtifact.capture(
        kind="forward",
        graph_module=make_fx(fn)(*args),
        example_inputs=args,
    )
    return chunk_artifact(
        task,
        (ChunkAxis(0), ChunkAxis(0) if fn is batch else None),
        args[0].shape[0],
        AxisChunks(8, axes),
    )


@pytest.mark.parametrize("fn", [batch, projection])
def test_direct_product_keeps_batched_or_flattened_geometry(fn):
    x = torch.randn(19, 3, 8, dtype=torch.float64)
    weight = torch.randn((19, 8, 12) if fn is batch else (12, 8), dtype=x.dtype)
    task = build(fn, (x, weight))
    child = executable(task)
    assert child.metadata["destination_leaves"] == [0]
    dests = []
    for graph in child.children.values():
        assert MATMUL_INTO in {n.target for n in graph.graph.nodes}
        graph.register_forward_pre_hook(lambda mod, args: dests.append(args[-1]))
    (actual,) = child(x, weight)
    torch.testing.assert_close(actual, fn(x, weight)[0], check_stride=True)
    assert [t.data_ptr() for t in dests] == [actual[i].data_ptr() for i in (0, 8, 16)]


def test_product_rejects_overlapping_or_wrong_shape_destination():
    x = torch.randn(8, 8)
    for out in (x, x.new_empty(7, 8), torch.randn_like(x).T):
        with pytest.raises(ValueError, match="disjoint contiguous"):
            MATMUL_INTO(out, x, x)


@pytest.mark.cuda
@pytest.mark.parametrize("fn", [batch, projection])
def test_restored_product_matches_same_shape_calls(fn):
    from localmotion.build.common import compile_artifacts
    from localmotion.pytorch.executable import restore_executable

    x = torch.randn(19, 16, 64, device="cuda", dtype=torch.bfloat16)
    weight = x.new_empty((19, 64, 128) if fn is batch else (128, 64)).normal_()
    task = build(fn, (x, weight))
    assert task.chunking.identity["destination_leaves"] == [0]
    code = compile_artifacts([task], x.device)[task.compatibility_digest]
    op = restore_executable(
        code.payload,
        dependencies=code.dependencies,
        numerical_contracts=code.numerical_contracts,
    )
    for value in (x, -x):
        expected = torch.cat(
            [
                fn(v, weight[i : i + 8] if fn is batch else weight)[0]
                for i, v in zip(range(0, 19, 8), value.split(8), strict=True)
            ]
        )
        (actual,) = op(value, weight)
        torch.testing.assert_close(actual, expected, check_stride=True, rtol=0, atol=0)
