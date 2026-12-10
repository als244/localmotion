"""File-ordered initialization uses only the slices assigned to this worker."""

import os
from threading import Barrier

import pytest
import torch

from engine_tests.execution._spill import MemorySpill
from engine_tests.execution.test_shard_initialization import fixture, host_storage
from localmotion.artifacts.tensors import TensorChunk
from localmotion.checkpoint import file_ranges
from localmotion.checkpoint.file_ranges import (
    FileRange,
    FileTensorInitializer,
    fill_file_ranges,
    read_file_rows,
)
from localmotion.execution.tensors import visit_tensors


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("elements", [1, 15])
def test_file_load_matches_callback_for_replicated_groups(tmp_path, rank, elements):
    # Physical storage uses group order (1, 0), (3, 2), including a padded or
    # empty last shard. The master copies locally and the moment starts at zero.
    payload = torch.arange(1, elements + 1, dtype=torch.bfloat16)
    path = tmp_path / "weights"
    path.write_bytes(payload.view(torch.uint8).numpy().tobytes())
    reference, expected = host_storage(fixture(elements), rank)
    worker, actual = host_storage(fixture(elements), rank)

    def scalar(request, destination):
        destination.copy_(
            payload[request.offset : request.offset + destination.numel()]
        )

    def ranges(request, count):
        assert request.name == "layer.weight"
        return [FileRange(path, request.offset * 2, count * 2)]

    visit_tensors(reference, scalar, 6, initialize=True)
    visit_tensors(
        worker,
        FileTensorInitializer(lambda *_: pytest.fail(), ranges),
        6,
        initialize=True,
    )
    for alias in expected:
        assert torch.equal(
            actual[alias].view(torch.uint8), expected[alias].view(torch.uint8)
        )


def test_physical_order_coalesces_disjoint_destinations_and_handles_short_reads(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights"
    path.write_bytes(bytes(range(24)))
    states = {
        name: torch.full((size,), 255, dtype=torch.uint8)
        for name, size in (("last", 7), ("joined", 9), ("generated", 2))
    }
    worker = MemorySpill(states)
    layout = {"last": [(16, 7)], "joined": [(11, 5), (7, 4)]}
    targets = [
        (name, TensorChunk(name, (len(v),), v.dtype, 0, len(v)), len(v))
        for name, v in states.items()
    ]
    calls = []
    preadv = os.preadv

    def short(fd, buffers, offset):
        calls.append((offset, len(buffers)))
        if len(calls) == 1:
            return preadv(fd, [buffers[0][:2]], offset)
        return preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", short)

    def ranges(request, count):
        if request.name in layout:
            return [
                FileRange(path, start, size) for start, size in layout[request.name]
            ]
        return None

    assert fill_file_ranges(targets, ranges, worker, 16) == set(layout)
    assert calls == [(7, 3), (9, 3)]
    assert states["last"].tolist() == list(range(16, 23))
    assert states["joined"].tolist() == [11, 12, 13, 14, 15, 7, 8, 9, 10]
    assert states["generated"].tolist() == [255, 255]
    path.write_bytes(b"short")
    with pytest.raises(EOFError):
        fill_file_ranges(targets, ranges, worker, 16)
    # Failed reads never commit a partially staged destination.
    assert len(worker.transfers) == 3
    with pytest.raises(ValueError, match="do not cover"):
        fill_file_ranges(targets, lambda *_: [], worker, 16)


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires preadv")
def test_file_rows_preserve_neighbours_on_short_and_split_reads(tmp_path, monkeypatch):
    rows = torch.arange(21, dtype=torch.int16).reshape(7, 3)
    path = tmp_path / "weights"
    path.write_bytes(b"prefix" + rows.numpy().tobytes())
    span = FileRange(path, 6, rows.nbytes)
    parent = torch.full((10, 3, 6), -1, dtype=rows.dtype)
    target = parent[1:8, 1, 2:5]
    expected = parent.clone()
    expected[1:8, 1, 2:5].copy_(rows)
    calls = []
    preadv = os.preadv

    def short(fd, buffers, offset):
        calls.append((offset, len(buffers)))
        return preadv(fd, [buffers[0][:3]] if len(calls) == 1 else buffers, offset)

    monkeypatch.setattr(os, "preadv", short)
    monkeypatch.setattr(os, "sysconf", lambda name: 3)
    assert not read_file_rows(None, target)
    assert not read_file_rows([span, span], target)
    assert not calls
    assert read_file_rows([span], target)
    assert torch.equal(parent, expected)
    assert calls == [(6, 3), (9, 3), (24, 3), (42, 1)]
    path.write_bytes(b"prefix")
    with pytest.raises(EOFError):
        read_file_rows([span], target)


@pytest.mark.parametrize("truncate", [False, True])
def test_large_contiguous_read_borrows_one_lease(tmp_path, monkeypatch, truncate):
    path = tmp_path / "tensor"
    payload = bytes(range(23))
    path.write_bytes(payload[:-1] if truncate else payload)
    value = torch.full((23,), 255, dtype=torch.uint8)
    spill = MemorySpill({"weight": value})
    target = TensorChunk("weight", (23,), value.dtype, 0, 23)
    barrier = Barrier(2, timeout=10)
    preadv = os.preadv

    def concurrent_read(fd, buffers, offset):
        if offset in (0, 11):
            barrier.wait()
        return preadv(fd, buffers, offset)

    monkeypatch.setattr(file_ranges, "_PARALLEL_READ_BYTES", 8)
    monkeypatch.setattr(os, "preadv", concurrent_read)

    def load():
        return fill_file_ranges(
            [("weight", target, 23)], lambda *_: [FileRange(path, 0, 23)], spill, 23
        )

    if truncate:
        with pytest.raises(EOFError):
            load()
        assert spill.transfers == []
        assert value.tolist() == [255] * 23
    else:
        assert load() == {"weight"}
        assert value.tolist() == list(payload)
        assert spill.transfers == [("weight", 0, 23, "write")]
