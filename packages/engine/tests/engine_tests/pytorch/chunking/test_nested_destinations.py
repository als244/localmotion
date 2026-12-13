"""Nested loops can borrow one disjoint parent slice per outer invocation."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_composition import compose, executable
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.chunking import ChunkAxis


def mixed(x, weight):
    first = x.sin()
    second = torch.nn.functional.silu(first)
    return first, second, second.cos(), second @ weight, second.sum(0)


def capture(x, weight):
    base = GraphArtifact.capture(
        kind="backward",
        graph_module=make_fx(mixed)(x, weight),
        example_inputs=(x, weight),
    )
    return compose(base, (ChunkAxis(0), None), x.shape[0])


def test_forwarded_storage_for_direct_and_assembled_results(monkeypatch):
    x, weight = torch.randn(29, 8), torch.randn(8, 8)
    task = capture(x, weight)
    # Both earlier results feed a later region. The last is a reduction.
    assert task.chunking.identity["destination_leaves"] == [2, 3]
    op = executable(task)
    targets = []
    for regions in (*op.children.values(), *op.accumulating_children.values()):
        inner = regions.children[max(regions.children)]
        original = inner.__call__

        def observe(*args, _destinations, run=original):
            targets.append(_destinations.copy())
            return run(*args, _destinations=_destinations)

        regions.children[max(regions.children)] = observe
    writes = []
    copy = torch.Tensor.copy_

    def record(dest, source, *args, **kwargs):
        writes.append((dest.untyped_storage()._cdata, dest.numel()))
        return copy(dest, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", record)
    result = op(x, weight)
    torch.testing.assert_close(result, mixed(x, weight), check_stride=True)
    for start, slices in zip((0, 11, 22), targets, strict=True):
        for leaf, parent in enumerate(result[2:4]):
            assert slices[leaf].data_ptr() == parent[start].data_ptr()
            assert slices[leaf].shape == parent[start : start + 11].shape
    # No outer (11 or 7 row) copies, including for an ordinary assembled
    # result. Its child may still copy a maximum of three rows at a time.
    for storage, n in writes:
        assert storage != result[2].untyped_storage()._cdata
        if storage == result[3].untyped_storage()._cdata:
            assert n <= 3 * 8


def test_outer_alignment_and_short_inner_adoption():
    weight = torch.randn(5, 5)
    x = torch.randn(29, 5)
    task = capture(x, weight)
    assert "destination_leaves" not in task.chunking.identity
    torch.testing.assert_close(executable(task)(x, weight), mixed(x, weight))


@pytest.mark.cuda
def test_restore_nested_destinations_with_accumulation_and_tail():
    from localmotion.build.common import compile_artifacts
    from localmotion.pytorch.executable import restore_executable

    x, weight = torch.randn(29, 8, device="cuda"), torch.randn(8, 8, device="cuda")
    task = capture(x, weight)
    assert task.chunking.identity["destination_leaves"] == [2, 3]
    compiled = compile_artifacts([task], x.device)[task.compatibility_digest]
    op = restore_executable(
        compiled.payload,
        dependencies=compiled.dependencies,
        numerical_contracts=compiled.numerical_contracts,
    )
    for v in (x, -x):
        torch.testing.assert_close(op(v, weight), mixed(v, weight), check_stride=True)


def test_one_call_tail_forwards_to_its_producer():
    # Two 11-row outer slices followed by a 2-row slice. The last region
    # normally adopts a single result, but here it can write directly.
    x, weight = torch.randn(24, 8), torch.randn(8, 8)
    task = capture(x, weight)
    op = executable(task)
    assert op.metadata["destination_leaves"] == [2, 3]
    calls = []
    tail = op.accumulating_children[2]
    child = tail.children[max(tail.children)]
    child.children[2].register_forward_pre_hook(lambda _, args: calls.append(args[-2:]))
    result = op(x, weight)
    torch.testing.assert_close(result, mixed(x, weight), check_stride=True)
    assert [v.data_ptr() for v in calls[0]] == [v[22:].data_ptr() for v in result[2:4]]
