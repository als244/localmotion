"""The child sees only safe dense views and the public storage contract wins."""

import pytest
import torch

from localmotion.pytorch.chunking.executable import ChunkedExecutable


def run(x, size, *, legacy=False, mutate=False, alias=False):
    parts, outputs = [], []

    def child(part):
        parts.append(part)
        if mutate:
            part.add_(2)
        result = part if mutate or alias else part + 2
        outputs.append(result)
        return (result,)

    view = dict(
        leaf_index=0,
        root_id=0,
        shape=x.shape,
        stride=x.stride(),
        offset_bytes=0,
        dtype=str(x.dtype),
    )
    root = dict(kind="fresh", minimum_span_bytes=x.nbytes)
    mutations = []
    if mutate:
        mutations.append(dict(input_position=0, replacement_output_leaf=0))
        root = dict(kind="input", source_input=0)
    storage = dict(output_views=[view], roots=[root], mutations=mutations)
    meta = dict(
        rows=x.size(0),
        chunk_size=size,
        storage=storage,
        accumulation_leaves=[],
        inputs=[dict(dim=0)],
        outputs=[dict(dim=0)],
        output_count=1,
        input_offsets=[0],
    )
    if not legacy:
        meta["borrow_slices"] = True
    (value,) = ChunkedExecutable(meta, {size: child, x.size(0): child, 1: child}, {})(x)
    return value, parts, outputs


def test_offsets_and_short_final_chunk_are_views():
    x = torch.randn(10, 4)[1:]
    value, parts, _ = run(x, 4)
    assert [v.data_ptr() for v in parts] == [x[i].data_ptr() for i in (0, 4, 8)]
    torch.testing.assert_close(value, x + 2)


@pytest.mark.parametrize("case", ["mutation", "unaligned", "transpose", "archive"])
def test_copy_when_storage_is_incompatible(case):
    x = torch.randn(8, 4)
    if case == "unaligned":
        x = torch.randn(33)[1:].view(8, 4)
    if case == "transpose":
        x = x.t()
    expected = x + 2
    value, parts, _ = run(x, 2, legacy=case == "archive", mutate=case == "mutation")
    assert all(
        part.untyped_storage()._cdata != x.untyped_storage()._cdata for part in parts
    )
    torch.testing.assert_close(value, expected)
    if case == "mutation":
        assert value.data_ptr() == x.data_ptr()


def test_single_iteration_adopts_only_fresh_child_storage():
    x = torch.randn(8, 4)
    value, _, outputs = run(x, 16)
    assert value is outputs[0]
    copy, _, _ = run(x, 16, alias=True)
    assert copy.data_ptr() != x.data_ptr()
    torch.testing.assert_close(copy, x)
    copy, _, outputs = run(x, 16, legacy=True)
    assert copy.data_ptr() != outputs[0].data_ptr()
