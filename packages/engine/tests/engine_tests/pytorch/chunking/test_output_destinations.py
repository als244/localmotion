"""Chunk results can share a call without sharing their destination storage."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_axis_vjp import executable
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.capture.gradients import accumulate_gradient_outputs
from localmotion.pytorch.chunking import AxisChunks, ChunkAxis
from localmotion.pytorch.chunking.transform import chunk_artifact


def chunked(f, *args, axis=None, size=4, kind="forward"):
    axis = axis or ChunkAxis(0)
    original = GraphArtifact.capture(
        kind=kind, graph_module=make_fx(f)(*args), example_inputs=args
    )
    rows = args[0].size(axis.dim) // (axis.before * axis.after)
    return chunk_artifact(
        original, (axis,) + (None,) * (len(args) - 1), rows, AxisChunks(size, {0: axis})
    )


def mixed(x):
    return x[:, 2:], x.sin(), x[:, :4].clone(), x.float().sum(0)


def test_creator_accumulator_and_tail_write_disjoint_parent_slices(monkeypatch):
    x = torch.randn(11, 8)
    artifact = chunked(mixed, x, kind="backward")
    op = executable(artifact)
    assert op.metadata["destination_leaves"] == [1, 2]
    assert op.accumulation_leaves == [3]
    calls = []

    def observe(_, args):
        calls.append((len(args), *args[-2:]))

    for child in (*op.children.values(), *op.accumulating_children.values()):
        child.register_forward_pre_hook(observe)

    # Only the parent assembly loop uses the Python method. FX uses aten.copy_.
    copies = []
    copy = torch.Tensor.copy_

    def record(dest, src, *args, **kwargs):
        copies.append(dest.untyped_storage()._cdata)
        return copy(dest, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", record)
    result = op(x)
    assert [argc for argc, *_ in calls] == [3, 4, 4]
    assert result[0].data_ptr() == x[:, 2:].data_ptr()
    for start, (_, first, second) in zip((0, 4, 8), calls, strict=True):
        for dest, parent in ((first, result[1]), (second, result[2])):
            assert dest.data_ptr() == parent[start].data_ptr()
            assert dest.shape == parent[start : start + 4].shape
            assert dest.untyped_storage()._cdata not in copies
    torch.testing.assert_close(result, mixed(x))


def test_shared_pointwise_result_and_independent_matrix_destination():
    def f(x, weight):
        shared = x.sin()
        return shared, shared.view_as(shared), x @ weight, x.cos()

    args = torch.randn(11, 8), torch.randn(8, 8)
    op = executable(chunked(f, *args))
    assert op.metadata["destination_leaves"] == [2, 3]
    result = op(*args)
    assert result[0].data_ptr() == result[1].data_ptr()
    assert len({y.data_ptr() for y in result}) == 3
    torch.testing.assert_close(result, f(*args))


def test_direct_result_does_not_replace_a_carried_activation_gradient():
    x = torch.randn(11, 8)
    prior = torch.randn_like(x)
    expected = x.cos(), prior + x.sin()
    with FakeTensorMode() as mode:
        sample = mode.from_tensor(x)
        base = GraphArtifact.capture(
            kind="backward",
            graph_module=make_fx(lambda x: (x.cos(), x.sin()))(sample),
            example_inputs=(sample,),
        )
    artifact = accumulate_gradient_outputs(base, (1,))
    op = executable(
        chunk_artifact(artifact, (ChunkAxis(0), None), 11, AxisChunks(4, {0: 0}))
    )
    assert op.metadata["destination_leaves"] == [0]
    result = op(x, prior)
    assert result[1].data_ptr() == prior.data_ptr()
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "shape,axis,size,directed",
    [
        ((1, 22, 4), ChunkAxis(1, after=2), 4, True),
        ((22, 4), ChunkAxis(0, before=2), 4, False),
        ((2, 11, 4), ChunkAxis(1), 4, False),
        ((11, 5), ChunkAxis(0), 3, False),  # unaligned second destination
        ((11, 8), ChunkAxis(0), 11, False),  # adopt the whole result
    ],
)
def test_destination_requires_one_aligned_interval(shape, axis, size, directed):
    x = torch.randn(shape)
    op = executable(chunked(lambda x: (x.sin(),), x, axis=axis, size=size))
    assert op.metadata.get("destination_leaves", []) == ([0] if directed else [])
    torch.testing.assert_close(op(x), (x.sin(),), check_stride=True)


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["forward", "backward"])
def test_compiled_multi_output_destinations_survive_restore(kind):
    from localmotion.build.common import compile_artifacts
    from localmotion.pytorch.executable import restore_executable

    x = torch.randn(35, 64, device="cuda", dtype=torch.bfloat16)
    artifact = chunked(mixed, x, size=16, kind=kind)
    assert artifact.chunking.identity["destination_leaves"] == [1, 2]
    compiled = compile_artifacts([artifact], x.device)[artifact.compatibility_digest]
    op = restore_executable(
        compiled.payload,
        dependencies=compiled.dependencies,
        numerical_contracts=compiled.numerical_contracts,
    )
    result = op(x)
    assert result[0].data_ptr() == x[:, 2:].data_ptr()
    torch.testing.assert_close(result, mixed(x))
