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


@pytest.mark.parametrize("schema", [6, 7])
@pytest.mark.parametrize("mutation", ["inplace", "replacement", "sliced"])
def test_single_iteration_with_accumulator(schema, mutation):
    x = torch.randn(8, 4)
    grad = torch.zeros_like(x)
    fresh = []
    axis = dict(dim=0)
    view = dict(
        leaf_index=0,
        root_id=0,
        shape=x.shape,
        stride=x.stride(),
        offset_bytes=0,
        dtype=str(x.dtype),
    )
    views = [view]
    roots = [dict(kind="fresh", minimum_span_bytes=x.nbytes)]
    replacement = mutation != "inplace"
    if replacement:
        views.append(dict(view, leaf_index=1, root_id=1))
        roots.append(dict(kind="input", source_input=1))
    storage = dict(
        output_views=views,
        roots=roots,
        mutations=[
            dict(input_position=1, replacement_output_leaf=1 if replacement else None)
        ],
    )
    meta = dict(
        schema=schema,
        rows=8,
        chunk_size=8,
        storage=storage,
        borrow_slices=True,
        inputs=[axis, axis if mutation == "sliced" else None],
        outputs=[axis]
        + ([axis if mutation == "sliced" else None] if replacement else []),
        output_count=len(views),
        input_offsets=[0, 0],
        accumulation_leaves=[],
    )

    def child(part, total):
        total.add_(part)
        fresh.append(part + 1)
        return (fresh[0], total) if replacement else (fresh[0],)

    output = ChunkedExecutable(meta, {8: child}, {})(x, grad)
    assert (output[0] is fresh[0]) == (schema == 7 and mutation == "inplace")
    torch.testing.assert_close(output[0], x + 1)
    torch.testing.assert_close(grad, x)
    if replacement:
        assert output[1].data_ptr() == grad.data_ptr()


@pytest.mark.parametrize(
    "layout", ["prefix", "offset", "reshape", "materialized", "old"]
)
def test_shared_chunk_root_elides_only_proven_duplicate_writes(layout, monkeypatch):
    x = torch.randn(9, 12)
    axis = dict(dim=0)

    def view(t):
        if layout == "reshape":
            return t.view(t.shape[0], 3, 4)
        return t[:, 4:] if layout == "offset" else t[:, :8]

    def child(t):
        y = t + 1
        small = view(y)
        return (small.clone() if layout == "materialized" else small, y)

    views = [
        dict(
            leaf_index=i,
            root_id=0,
            shape=t.shape,
            stride=t.stride(),
            offset_bytes=t.storage_offset() * t.element_size(),
            dtype=str(t.dtype),
        )
        for i, t in enumerate((view(x), x))
    ]
    meta = dict(
        schema=6 if layout == "old" else 7,
        rows=9,
        chunk_size=4,
        borrow_slices=True,
        storage=dict(
            output_views=views,
            roots=[dict(kind="fresh", minimum_span_bytes=x.nbytes)],
            mutations=[],
        ),
        inputs=[axis],
        outputs=[axis, axis],
        input_offsets=[0],
        output_count=2,
        accumulation_leaves=[],
    )
    sizes = []
    copy = torch.Tensor.copy_

    def track(target, source):
        sizes.append(target.numel())
        return copy(target, source)

    monkeypatch.setattr(torch.Tensor, "copy_", track)
    small, whole = ChunkedExecutable(meta, {4: child, 1: child}, {})(x)
    assert len(sizes) == (6 if layout in ("materialized", "old") else 3)
    assert small.is_set_to(view(whole))
    torch.testing.assert_close(whole, x + 1)
    torch.testing.assert_close(small, view(x + 1))


def test_covered_copy_requires_same_byte_mapping_inside_the_chunk():
    from localmotion.pytorch.chunking.boundary import covered_by_copy

    x = torch.arange(60).reshape(6, 10)
    y = torch.empty_like(x)
    # Offset from the two chunk starts agrees even when their storage
    # offsets within the respective allocations differ.
    src = x[1:4]
    dst = y[2:5]
    assert covered_by_copy(dst[:, 2:5], src[:, 2:5], dst, src)
    assert not covered_by_copy(dst[:, 2:5], src[:, 1:4], dst, src)
    assert not covered_by_copy(dst[:, 2:5], src[:, 2:5].t(), dst, src)
    assert not covered_by_copy(dst, src, dst[:, :8], src[:, :8])
    assert not covered_by_copy(y[4:], x[3:5], dst, src)
    assert not covered_by_copy(dst, src.clone(), dst, src)
    assert not covered_by_copy(dst.clone(), src, dst, src)
    assert not covered_by_copy(dst, src, dst.t(), src.t())
    # A complex conjugate view shares storage but exposes different values.
    c = src.cfloat()
    d = torch.empty_like(c)
    assert not covered_by_copy(d, c.conj(), d, c)
