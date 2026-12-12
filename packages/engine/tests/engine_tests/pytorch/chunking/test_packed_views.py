"""Region boundaries can carry one packed result for several matrix products."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_regions import RegionChunks, region_executable
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.chunking import ChunkRegions
from localmotion.pytorch.chunking.packed_views import reuse_packed_views
from localmotion.pytorch.chunking.regions import region_artifact
from localmotion.pytorch.partition import IsolateOperations
from localmotion.pytorch.partition.policy import resolve_partition_assignments


def _regions():
    return IsolateOperations(("aten.cat.default",), base="whole")


@pytest.mark.parametrize("rows", [12, 17])
@pytest.mark.parametrize("reuse", [False, True])
def test_reuse_packed_gradient_across_chunked_regions(rows, reuse):
    def backward(x, y, z, a, b, w):
        packed = x + y
        left, right = packed.split([3, 5], dim=-1)
        left = left.view(rows, 3)
        right = right.view(rows, 5)
        db = torch.cat((left.T @ z, right.T @ z))
        return db, left @ a, right @ b, packed.view(rows, 8) @ w

    torch.manual_seed(93)
    inputs = tuple(
        torch.randn(shape, dtype=torch.float64)
        for shape in ((1, rows, 8), (1, rows, 8), (rows, 4), (3, 4), (5, 4), (8, 4))
    )
    graph = make_fx(backward)(*inputs)
    base = GraphArtifact.capture(
        kind="backward", graph_module=graph, example_inputs=inputs
    )
    policy = ChunkRegions(_regions(), RegionChunks(rows), reuse_packed_views=reuse)
    task = region_artifact(base, policy, stage_id="vjp", variant="save")
    first, _, last = task.regions.children
    assert first.output_count == (3 if reuse else 5)
    assert last.argument_count == (4 if reuse else 6)
    assert ("aten.split_with_sizes.default" in last.operator_targets) == reuse
    assert task.storage_contract == base.storage_contract
    torch.testing.assert_close(region_executable(task)(*inputs), backward(*inputs))


def test_one_strided_slice_rebuilt_once_per_destination():
    def backward(x, y, a, b, c):
        packed = x * y
        middle = packed[:, 1:4]
        first = torch.cat((middle @ a, middle @ a))
        second = torch.cat((middle @ a, middle @ b, packed @ c))
        return first, second, middle @ b, packed @ c

    args = tuple(torch.randn(s) for s in [(11, 6), (11, 6), (3, 2), (3, 2), (6, 2)])
    graph = make_fx(backward)(*args)
    assignments, _ = resolve_partition_assignments(graph, graph, _regions())
    reuse_packed_views(graph, assignments)
    uses = [n for n in graph.graph.nodes if n.target is torch.ops.aten.mm.default]
    slices = [
        n.args[0] for n in uses if n.args[0].target is torch.ops.aten.slice.Tensor
    ]
    assert len(slices) == 5
    assert len(set(slices)) == 3
    assert all(
        assignments[n] == assignments[n.args[0]] for n in uses if n.args[0] in slices
    )
    torch.testing.assert_close(graph(*args), backward(*args), rtol=0, atol=0)


@pytest.mark.parametrize("reason", ["mutation", "escaped", "separate"])
def test_unsafe_or_unnecessary_view_rebuild_is_skipped(reason):
    def backward(x, y, a, b):
        packed = x + y
        view = packed[:, :3]
        early = view @ a
        fence = torch.cat((early, early))
        if reason == "mutation":
            packed.add_(y)
        full = x if reason == "separate" else packed
        return fence, view @ a, full @ b, view if reason == "escaped" else None

    args = tuple(torch.randn(s) for s in [(7, 5), (7, 5), (3, 2), (5, 2)])
    graph = make_fx(backward)(*args)
    assignments, _ = resolve_partition_assignments(graph, graph, _regions())
    before = graph.code
    reuse_packed_views(graph, assignments)
    assert graph.code == before
