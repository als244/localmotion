"""Sparse reads, eviction, and logical checkpoint export with a tiny row cache."""

import numpy as np
import pytest
import torch

from localmotion.build.mapped import FileCache
from localmotion.checkpoint.file_ranges import FileRange
from localmotion.execution.file_cache import FileRowCache


def make_cache():
    spec = FileCache(rows=3, row_bytes=10)
    host = torch.empty(spec.nbytes, dtype=torch.uint8)
    cache = FileRowCache(host, (12, 5), torch.int16)
    return cache, host


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_recomputed_ids_reuse_exact_slot_order(tmp_path, monkeypatch, dtype):
    cache, host = make_cache()
    path = tmp_path / "rows"
    weights = torch.arange(60, dtype=torch.int16).reshape(12, 5)
    path.write_bytes(weights.numpy().tobytes())
    cache.bind([FileRange(path, 0, weights.nbytes)])
    scratch = host[-24:].view(dtype)[:3]
    slots = host[-24:].view(torch.int64)

    def lookup(ids):
        # Simulate D2H overwriting the same pinned bytes as the previous slots.
        scratch.copy_(torch.tensor(ids, dtype=dtype))
        cache.resolve(scratch.numpy())
        assert torch.equal(
            host[:30].view(torch.int16).reshape(3, 5)[slots], weights[ids]
        )

    lookup([7, 4, 7])
    with monkeypatch.context() as patch:
        patch.setattr(np, "unique", lambda *a, **k: pytest.fail("sorted twice"))
        lookup([7, 4, 7])
    lookup([4, 7, 7])
    lookup([9, 8, 11])
    lookup([7, 4, 7])


def test_short_read_invalidates_overwritten_slots(tmp_path):
    cache, host = make_cache()
    path = tmp_path / "rows"
    weights = torch.arange(60, dtype=torch.int16).reshape(12, 5)
    path.write_bytes(weights.numpy().tobytes())
    cache.bind([FileRange(path, 0, weights.nbytes)])
    ids = np.array([0, 1, 2])
    cache.resolve(ids)
    with path.open("r+b") as stream:
        stream.truncate(47)
    # The first complete row and part of the second have overwritten old hits.
    with pytest.raises(EOFError, match="checkpoint ended"):
        cache.resolve(np.array([3, 4, 5]))
    cache.resolve(ids)
    slots = host[-24:].view(torch.int64)
    assert torch.equal(host[:30].view(torch.int16).reshape(3, 5)[slots], weights[:3])


def test_file_order_hits_eviction_and_bounded_export(tmp_path, monkeypatch):
    weights = torch.arange(60, dtype=torch.int16).reshape(12, 5)
    first, second = tmp_path / "z", tmp_path / "a"
    first.write_bytes(b"header" + weights[:7].numpy().tobytes())
    second.write_bytes(b"x" + weights[7:].numpy().tobytes())
    cache, host = make_cache()
    reads = []
    load = cache._load

    def record(rows, slots):
        reads.append(rows.tolist())
        load(rows, slots)

    monkeypatch.setattr(cache, "_load", record)
    cache.bind([FileRange(first, 6, 70), FileRange(second, 1, 50)])
    assert not reads
    # The files may be renamed between initialization and a lookup.
    first.rename(tmp_path / "old")
    for ids in ([11, 0, 6], [0, 6, 0], [7, 11, 7], [6, 11, 0]):
        cache.resolve(np.array(ids))
        slots = host[-24:].view(torch.long)
        actual = host[:30].view(torch.int16).reshape(3, 5)[slots]
        assert torch.equal(actual, weights[ids])
    assert reads[:2] == [[0, 6, 11], [7]]
    parts = []
    for offset, data in cache.export(torch.int16, 9):
        assert offset == 4 * len(parts)
        assert data.nbytes <= 9
        parts.append(data.clone())
    assert torch.equal(torch.cat(parts), weights.flatten())
    for row in (-1, 12):
        with pytest.raises(IndexError, match="out of range"):
            cache.resolve(np.array([row]))


def test_reinitialize_discards_stale_rows(tmp_path):
    cache, host = make_cache()
    path = tmp_path / "weights"
    path.write_bytes(bytes(120))
    cache.bind([FileRange(path, 0, 120)])
    cache.resolve(np.array([2]))
    assert not host[:10].any()

    for start, data in cache.initialize(torch.int16, 8):
        assert data.numel() <= 4
        data.copy_(torch.arange(start, start + data.numel()))

    cache.resolve(np.array([2]))
    assert torch.equal(host[:10].view(torch.int16), torch.arange(10, 15))
    assert path.read_bytes() == bytes(120)


def test_invalid_checkpoint_rejected_before_lookup(tmp_path):
    cache, _ = make_cache()
    path = tmp_path / "weights"
    path.write_bytes(bytes(120))
    with pytest.raises(RuntimeError, match="uninitialized"):
        cache.resolve(np.array([0]))
    with pytest.raises(ValueError, match="outside"):
        cache.bind([FileRange(path, 1, 120)])
    with pytest.raises(ValueError, match="complete rows"):
        cache.bind([FileRange(path, 0, 1)])
    with pytest.raises(ValueError, match="cover"):
        cache.bind([FileRange(path, 0, 110)])


def test_reject_invalid_storage_and_id_geometry(tmp_path):
    cache, host = make_cache()
    with pytest.raises(ValueError, match="contiguous host"):
        FileRowCache(host.repeat(2)[::2], (12, 5), torch.int16)
    path = tmp_path / "weights"
    path.write_bytes(bytes(120))
    cache.bind([FileRange(path, 0, 120)])
    for ids in (np.array([0.5]), np.array([[1]])):
        with pytest.raises(ValueError, match="vector"):
            cache.resolve(ids)
    with pytest.raises(ValueError, match="capacity"):
        cache.resolve(np.arange(4))


def test_parallel_misses_and_repeated_evictions(tmp_path):
    rng = np.random.default_rng(555)
    data = rng.integers(0, 256, (8192, 17), dtype=np.uint8)
    spec = FileCache(rows=500, row_bytes=17)
    path = tmp_path / "weights"
    # Two unaligned ranges share one file descriptor in reverse file order.
    half = data.nbytes // 2
    path.write_bytes(b"head" + data[4096:].tobytes() + b"gap" + data[:4096].tobytes())
    host = torch.empty(spec.nbytes, dtype=torch.uint8)
    cache = FileRowCache(host, data.shape, torch.uint8)
    cache.bind([FileRange(path, half + 7, half), FileRange(path, 4, half)])
    for _ in range(5):
        ids = rng.integers(0, 8192, 500)
        cache.resolve(ids)
        slots = host[-8 * 500 :].view(torch.int64).numpy()
        np.testing.assert_array_equal(
            host[: 500 * 17].numpy().reshape(-1, 17)[slots], data[ids]
        )


@pytest.mark.cuda
def test_frozen_embedding_plan_cold_execution_and_checkpoint(tmp_path):
    from engine_tests.execution.helpers import run_worker, save_plan
    from localmotion import build_forward

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = torch.nn.Embedding(513, 9, device="meta").requires_grad_(False)
    program = build_forward(
        model,
        example_args=(torch.arange(10, dtype=torch.int32).view(2, 5),),
        mapped_parameters={"weight": "ssd"},
        ssd_cache_rows={"weight": 3},
    )
    plan = save_plan(program, tmp_path)
    (group,) = (a for a in plan.program.alias_groups if a.mapped_backing)
    assert group.size_bytes == 513 * 9 * 4
    assert group.mapped_cache_bytes == FileCache(3, 9 * 4).nbytes
    run_worker(tmp_path, "_file_cache.py")


@pytest.mark.cuda
def test_file_embedding_accumulation_and_adamw_match_eager(tmp_path):
    from engine_tests.build.test_training import objective
    from engine_tests.execution.test_chunked_saved_plan import _verify_saved
    from localmotion import build_step

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def model():
        return torch.nn.Sequential(
            torch.nn.Embedding(100, 8).requires_grad_(False),
            torch.nn.Linear(8, 4),
        )

    torch.manual_seed(789)
    samples = [
        ((torch.tensor(ids),), {"labels": torch.randn(6, 4)})
        for ids in ([9, 5, 9, 98, 6, 3], [3, 6, 80, 11, 6, 99])
    ]
    with torch.device("meta"):
        template = model()
    program = build_step(
        template,
        example_calls=samples,
        objective=objective,
        optimizer=torch.optim.AdamW(template.parameters(), foreach=False),
        mapped_parameters={"0.weight": "ssd"},
        ssd_cache_rows={"0.weight": 2},
    )
    _verify_saved(program, model(), samples, "step", tmp_path)
