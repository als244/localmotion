"""A packed input can only write a free SSD bank, including across replay."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from engine_tests.training.test_input_spool import pipeline
from localmotion.build.mapped import FileCache
from localmotion.checkpoint.file_ranges import FileRange
from localmotion.execution.file_cache import FileRowCache
from localmotion.orchestration.launch.row_hints import offer_rows
from localmotion.training.inputs.adapters import InputBinding, RowLookup
from localmotion.training.inputs.spool import SpooledFrame
from localmotion.training.worker.row_prefetch import RowPrefetch, Visits, visits
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.tensors import storage_dtype


def ids(i):
    return np.array([i, i + 1, i, 11])


@contextmanager
def setup(tmp_path, *, width=2, exact=True, pinned=False):
    budget = BufferBudget(8 << 20)
    spec = FileCache(4, 10, double_buffer=True)
    host = torch.empty(width * spec.nbytes, dtype=torch.uint8, pin_memory=pinned)
    table = FileRowCache(
        host, (12, 5), torch.int16, double_buffer=True, prefetch_width=width
    )
    weights = torch.arange(60, dtype=torch.int16).reshape(12, 5)
    path = tmp_path / "table"
    path.write_bytes(weights.numpy().tobytes())
    table.bind([FileRange(path, 0, weights.nbytes)])
    calls = []

    def predict(arrays):
        i = int(arrays["inputs", "sequence_metadata"].flat[0])
        calls.append(i)
        return ids(i)

    original = next(iter(pipeline()[4].values()))
    binding = InputBinding(
        original.layout,
        replace(
            original.adapter, row_lookups={"w": RowLookup(4, predict, exact=exact)}
        ),
    )
    frame = binding.frame
    frames = []
    for i in range(6):
        fields = {
            k: np.full(shape, i, dtype=storage_dtype(frame.dtypes[k]))
            for k, shape in frame.shapes.items()
        }
        source = tmp_path / f"frame-{i}"
        with source.open("wb") as stream:
            ref = frame.write(stream, fields, budget, "input")
        frames.append(SpooledFrame(source, binding, ref))
    reader = RowPrefetch(tmp_path, 0, {"w": table}, [binding], budget)
    try:
        yield reader, table, frames, calls, host, weights
    finally:
        reader.close()
    assert budget.used == (0, 0)
    assert not list(tmp_path.glob("*.sock"))


def traversal(num, width=2):
    groups = tuple(tuple(range(i, i + width)) for i in range(0, num, width))
    return Visits(
        groups, {f"{op}{i}": divmod(i, width) for i in range(num) for op in "fb"}
    )


def test_selected_traversal_handles_wide_replays_and_skips_unrelated_tasks():
    order = [0, 1, 2, 3, 3, 2, 1, 0]
    tasks = [
        SimpleNamespace(task_id=str(i), inputs=("weight",)) for i in range(len(order))
    ]
    names = {
        str(i): f"example_{m:04d}.stage_0002.recompute.forward"
        for i, m in enumerate(order)
    }
    tasks.insert(0, SimpleNamespace(task_id="other", inputs=("other",)))
    bindings = {"mapped_prefetch": ["table"], "task_names": names}
    plan = SimpleNamespace(
        program=SimpleNamespace(
            bindings=bindings,
            objects=[SimpleNamespace(object_id="weight", alias_group_id="table")],
        ),
        selections={},
        _costed_program=SimpleNamespace(selected_tasks=lambda _: tasks),
    )
    selected = visits(plan, 2)
    assert selected.groups == ((0, 1), (2, 3), (1, 0))
    assert [selected.groups[g][i] for g, i in selected.tasks.values()] == order
    names.clear()
    assert visits(plan, 2) == Visits((), {})
    bindings["forward_templates"] = [
        [str(i) for i, m in enumerate(order) if m == k] for k in range(4)
    ]
    assert visits(plan, 2) == selected


@pytest.mark.parametrize("match", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_speculative_pair_needs_verified_frames_and_exact_opt_in(
    tmp_path, match, exact, monkeypatch
):
    with setup(tmp_path, exact=exact) as (reader, table, frames, calls, _, weights):
        queued = frames[:2] if match else frames[2:4]
        processed = Event()
        offer = reader._offer

        def observed_offer(offered):
            offer(offered)
            processed.set()

        monkeypatch.setattr(reader, "_offer", observed_offer)
        offer_rows(tmp_path, 0, [(f.path, f.reference.sha256) for f in queued])
        assert processed.wait(5)
        with reader.invocation(frames[:2], traversal(2)):
            for i in (0, 1):
                bank, count = reader.select(table, f"f{i}")
                assert count == (4 if exact else 0)
                np.testing.assert_array_equal(
                    bank._data[bank._indices].view(np.int16), weights[ids(i)].numpy()
                )
        assert calls == ([0, 1] if match else [2, 3, 0, 1])


def test_lookahead_reuses_last_bank_only_after_device_read(tmp_path, monkeypatch):
    with setup(tmp_path) as (reader, table, frames, calls, _, weights):
        waiting, release = Event(), Event()

        def wait():
            waiting.set()
            assert release.wait(5)

        with reader.invocation(frames, traversal(6)):
            for i in (0, 1, 1, 0):
                bank, _ = reader.select(table, f"f{i}")
                assert bank is table.bank(i)
            monkeypatch.setattr(table, "wait_for_read", wait)
            try:
                # The next pair is already in flight. Its read does not block on
                # the background writer waiting to reuse the previous pair.
                assert reader.select(table, "f2")[0] is table.bank(2)
                assert waiting.wait(5)
                assert calls == [0, 1, 2, 3]
                np.testing.assert_array_equal(
                    table._data[table._indices].view(np.int16), weights[ids(0)].numpy()
                )
            finally:
                release.set()
            for i in (3, 3, 2, 4, 5, 5, 4):
                bank, count = reader.select(table, f"b{i}")
                assert count == 4
                np.testing.assert_array_equal(
                    bank._data[bank._indices].view(np.int16), weights[ids(i)].numpy()
                )
        assert calls == list(range(6))


@pytest.mark.parametrize("action", ["begin", "invalidate", "close"])
def test_early_next_frame_waits_for_the_pending_bank(tmp_path, action, monkeypatch):
    with setup(tmp_path, width=1) as (reader, table, frames, calls, _, _):
        waiting, returned = Event(), Event()
        wait = reader._available.wait

        def observed_wait(*args):
            waiting.set()
            result = wait(*args)
            returned.set()
            return result

        reader._offer(frames[:1])
        monkeypatch.setattr(reader._available, "wait", observed_wait)
        offer_rows(tmp_path, 0, [(frames[0].path, frames[0].reference.sha256)])
        assert waiting.wait(5)
        assert calls == [0]
        if action == "begin":
            with reader.invocation(frames[:1], traversal(1, 1)):
                assert reader.select(table, "f0")[0] is table.bank(0)
                assert returned.wait(5)
            with reader.invocation(frames[:1], traversal(1, 1)):
                assert reader.select(table, "f0")[0] is table.bank(1)
            assert calls == [0, 0]
        else:
            getattr(reader, action)()
            assert returned.wait(5)
            assert calls == [0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("failed", [False, True])
def test_untrusted_or_failed_prediction_uses_device_ids(tmp_path, monkeypatch, failed):
    from localmotion.pytorch.file_embedding import active_caches, file_embedding
    from localmotion.pytorch.mapped import device_view

    with setup(tmp_path, width=1, exact=failed, pinned=True) as (
        reader,
        table,
        frames,
        _,
        host,
        weights,
    ):
        if failed:

            def unavailable(*_):
                raise ValueError("unavailable")

            monkeypatch.setattr(InputBinding, "frame_arrays", unavailable)

        owner = device_view(host, torch.device("cuda"))
        mapped = owner[:40].view(torch.int16).view(4, 5)
        tokens = torch.tensor(ids(3), device="cuda")
        with reader.invocation(frames[:1], traversal(1, 1)):
            token = active_caches.set(({mapped.data_ptr(): table}, "f0"))
            try:
                result = file_embedding(tokens, mapped, None)
            finally:
                active_caches.reset(token)
        assert torch.equal(result.cpu(), weights[ids(3)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_prefetched_gather_and_replay_do_not_synchronize(tmp_path):
    from localmotion.pytorch.file_embedding import active_caches, file_embedding
    from localmotion.pytorch.mapped import device_view

    with setup(tmp_path, pinned=True) as (reader, table, frames, calls, host, weights):
        owner = device_view(host, torch.device("cuda"))
        mapped = owner[:40].view(torch.int16).view(4, 5)
        tokens = [torch.tensor(ids(i), device="cuda") for i in range(len(frames))]
        outputs = []
        with reader.invocation(frames, traversal(6)):
            for start in range(0, 6, 2):
                for op, i in (
                    ("f", start),
                    ("f", start + 1),
                    ("b", start + 1),
                    ("b", start),
                ):
                    token = active_caches.set(({mapped.data_ptr(): table}, f"{op}{i}"))
                    old = torch.cuda.get_sync_debug_mode()
                    try:
                        torch.cuda.set_sync_debug_mode("error")
                        outputs.append((i, file_embedding(tokens[i], mapped, None)))
                    finally:
                        torch.cuda.set_sync_debug_mode(old)
                        active_caches.reset(token)
        assert calls == list(range(6))
        for i, result in outputs:
            assert torch.equal(result.cpu(), weights[ids(i)])
