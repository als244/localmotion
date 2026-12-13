"""Opaque operator destinations preserve public aliases and internal readers."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_composition import executable
from localmotion.errors import CaptureError
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.chunking import AxisChunks, ChunkAxis, OperatorRule
from localmotion.pytorch.chunking.transform import chunk_artifact


@torch.library.custom_op("chunk_output_test::pair", mutates_args=())
def pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x.square(), x.sum(-1)


@pair.register_fake
def _pair_fake(x):
    return x.new_empty(x.shape), x.new_empty(x.shape[:-1])


@torch.library.custom_op("chunk_output_test::into", mutates_args=("out",))
def into(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    torch.square(x, out=out)
    return x.sum(-1)


@into.register_fake
def _into_fake(out, x):
    return x.new_empty(x.shape[:-1])


def outputs(x):
    y, stat = pair(x)
    return y[:, 2:], y.view(x.size(0), 2, 4), stat, y * stat[:, None]


def build(x, destination="chunk_output_test.into.default", f=outputs):
    graph = GraphArtifact.capture(
        kind="forward", graph_module=make_fx(f)(x), example_inputs=(x,)
    )
    rule = OperatorRule(
        "chunk_output_test.pair.default", "1", (0, 0), destination=destination
    )
    return chunk_artifact(
        graph, (ChunkAxis(0),), x.size(0), AxisChunks(4, {0: 0}, rules=(rule,))
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_whole_result_owns_a_strided_view_and_preserves_auxiliary(enabled):
    x = torch.randn(11, 8)
    task = build(x) if enabled else build(x, None)
    op = executable(task)
    assert op.metadata["destination_leaves"] == ([1, 3] if enabled else [3])
    for child in op.children.values():
        assert ("chunk_output_test.into" in child.code) == enabled
        assert ("chunk_output_test.pair" in child.code) == (not enabled)
    actual = op(x)
    torch.testing.assert_close(actual, outputs(x), check_stride=True)
    assert actual[0].data_ptr() == actual[1].view_as(x)[:, 2:].data_ptr()


def test_partial_view_cannot_own_the_result():
    x = torch.randn(11, 8)

    def partial(x):
        return pair(x)[0][:, 2:]

    op = executable(build(x, f=partial))
    assert "destination_leaves" not in op.metadata
    torch.testing.assert_close(op(x)[0], partial(x), check_stride=True)


def test_invalid_writable_schema_fails_before_launch():
    with pytest.raises(CaptureError, match="invalid writable destination schema"):
        build(torch.randn(13, 8), "chunk_output_test.pair.default")
