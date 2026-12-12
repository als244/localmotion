"""A queued input may only write the inactive SSD lease."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import torch

from engine_tests.training.test_input_spool import pipeline
from localmotion.build.mapped import FileCache
from localmotion.checkpoint.file_ranges import FileRange
from localmotion.execution.file_cache import FileRowCache
from localmotion.orchestration.launch.row_hints import offer_rows
from localmotion.training.inputs.adapters import InputBinding, RowLookup
from localmotion.training.worker.row_prefetch import RowPrefetch
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.tensors import storage_dtype


@pytest.mark.parametrize("match", [False, True])
def test_direct_frame_hint_rotates_only_on_matching_digest(tmp_path, match):
    budget = BufferBudget(8 << 20)
    started, release = Event(), Event()
    spec = FileCache(4, 10, double_buffer=True)
    host = torch.empty(spec.nbytes, dtype=torch.uint8)
    table = FileRowCache(host, (12, 5), torch.int16, double_buffer=True)
    weights = torch.arange(60, dtype=torch.int16).reshape(12, 5)
    path = tmp_path / "table"
    path.write_bytes(weights.numpy().tobytes())
    table.bind([FileRange(path, 0, weights.nbytes)])
    table.resolve(np.array([1, 2, 3, 4]))
    before = host[: spec.nbytes // 2].clone()

    def predict(arrays):
        assert arrays
        started.set()
        assert release.wait(10)
        return np.array([9, 6, 9, 11])

    original = next(iter(pipeline()[4].values()))
    binding = InputBinding(
        original.layout,
        replace(original.adapter, row_lookups={"w": RowLookup(4, predict)}),
    )
    frame = binding.frame
    fields = {
        k: np.zeros(shape, dtype=storage_dtype(frame.dtypes[k]))
        for k, shape in frame.shapes.items()
    }
    source = tmp_path / "input"
    with source.open("wb") as stream:
        ref = frame.write(stream, fields, budget, "input")
    reader = RowPrefetch(tmp_path, 0, {"w": table}, [binding], budget)
    try:
        offer_rows(tmp_path, 0, source, ref.sha256)
        source.unlink()
        assert started.wait(5)
        assert table.current() is table
        assert torch.equal(before, host[: spec.nbytes // 2])
        reader.begin(ref.sha256 if match else "0" * 64)
        with ThreadPoolExecutor(max_workers=1) as pool:
            lookup = pool.submit(table.current)
            if match:
                assert not lookup.done()
            else:
                assert lookup.result(1) is table
            release.set()
            active = lookup.result(5)
        reader.invalidate()
        if match:
            assert active is table.peer
            assert active.offset_bytes == spec.nbytes // 2
            read = active._data[active._indices].view(np.int16)
            np.testing.assert_array_equal(read, weights[[9, 6, 9, 11]].numpy())
            # A hint never overrides the real lookup.
            active.resolve(np.array([2, 11, 10, 6]))
            np.testing.assert_array_equal(
                active._data[active._indices].view(np.int16),
                weights[[2, 11, 10, 6]].numpy(),
            )
        assert torch.equal(before, host[: spec.nbytes // 2])
    finally:
        release.set()
        reader.close()
    assert budget.used == (0, 0)
    assert not list(tmp_path.glob("*.sock"))


@pytest.mark.parametrize("action", ["begin", "invalidate", "close"])
def test_early_next_frame_waits_for_the_pending_bank(tmp_path, action, monkeypatch):
    budget = BufferBudget(8 << 20)
    original = next(iter(pipeline()[4].values()))
    calls = []

    def predict(arrays):
        calls.append(1)
        return np.array([2])

    binding = InputBinding(
        original.layout,
        replace(original.adapter, row_lookups={"w": RowLookup(1, predict)}),
    )
    frame = binding.frame
    source = tmp_path / "frame"
    with source.open("wb") as stream:
        ref = frame.write(
            stream,
            {
                k: np.zeros(shape, dtype=storage_dtype(frame.dtypes[k]))
                for k, shape in frame.shapes.items()
            },
            budget,
            "input",
        )
    weights = tmp_path / "weights"
    weights.write_bytes(bytes(range(16)))
    host = torch.empty(FileCache(1, 4, double_buffer=True).nbytes, dtype=torch.uint8)
    table = FileRowCache(host, (4, 2), torch.int16, double_buffer=True)
    table.bind([FileRange(weights, 0, 16)])
    reader = RowPrefetch(tmp_path, 0, {"w": table}, [binding], budget)
    waiting, returned = Event(), Event()
    wait = reader._available.wait
    fill = reader._fill

    def observed_wait(*args):
        waiting.set()
        return wait(*args)

    def observed_fill(*args):
        fill(*args)
        returned.set()

    try:
        # Two consecutive calls can legitimately use the same packed data.
        fill(ref.sha256, source)
        monkeypatch.setattr(reader._available, "wait", observed_wait)
        monkeypatch.setattr(reader, "_fill", observed_fill)
        offer_rows(tmp_path, 0, source, ref.sha256)
        assert waiting.wait(5)
        assert calls == [1]
        if action == "begin":
            reader.begin(ref.sha256)
            assert table.current() is table.peer
            assert returned.wait(5)
            reader.begin(ref.sha256)
            assert table.current() is table
            assert calls == [1, 1]
        else:
            getattr(reader, action)()
            assert returned.wait(5)
            assert calls == [1]
    finally:
        reader.close()
    assert budget.used == (0, 0)
