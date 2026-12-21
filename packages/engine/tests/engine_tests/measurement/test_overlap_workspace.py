"""Do not evict the conditioned task's allocator workspace during timing."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from localmotion import Measurements, TaskMeasurement
from localmotion.measurement import overlap


def _session(monkeypatch, *, peer_timeout=False, fail=None):
    calls = []
    monkeypatch.setattr(overlap.torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        overlap.torch.cuda, "empty_cache", lambda: calls.append("clear")
    )
    monkeypatch.setattr(
        overlap.torch.cuda, "mem_get_info", lambda device: ((32 << 20) + 288, 1 << 30)
    )

    class Buffer:
        def __init__(self, size, stream):
            calls.append(("buffer", size))
            if fail == "buffer" and size == 128:
                raise torch.OutOfMemoryError("buffer")

        def close(self):
            calls.append("close")

    monkeypatch.setattr(overlap, "ProbeWorkspace", Buffer)

    def warm(invoke, stream):
        first = calls[-1] == ("buffer", 128)
        calls.append("warm")
        if fail == "all" or (first and fail == "warmup"):
            raise torch.OutOfMemoryError("task")
        if fail == "other":
            raise RuntimeError("kernel failed")
        return 0

    monkeypatch.setattr(overlap, "task_collective_count", warm)
    used_buffers = []

    def measure(invoke, stream, runtime, route, groups, **kwargs):
        assert calls.index("clear") < calls.index("warm")
        used_buffers.append(kwargs["workspace"])
        calls.append(("probe", route.bytes))
        return {"rates": (0.8, 0.5), "logical_rank": 0}

    monkeypatch.setattr(overlap, "measure_route", measure)
    value = object.__new__(overlap._OverlapSession)
    value.selection = None
    value.measurements, value.cached_routes = Measurements(), {}
    value.baseline = {
        "task": TaskMeasurement(
            0.01, 128, "implementation", metadata={"warmup_persistent_bytes": [16]}
        )
    }
    value.routes = tuple(
        SimpleNamespace(timing_class="collective_test", bytes=n, buffer_bytes=n)
        for n in (64, 128, 144)
    )

    def gather(row):
        if isinstance(row, dict) and "rates" in row:
            return [row, {**row, "logical_rank": 1, "gate_expired": peer_timeout}]
        if fail == "peer" and type(row) is int and calls.count("warm") == 1:
            return [row, None]
        return [row]

    def check(error):
        if error:
            raise RuntimeError(error)

    value.groups = SimpleNamespace(gather=gather, check=check)
    stream = SimpleNamespace(synchronize=lambda: calls.append("sync"))
    value.device, value.streams = "cuda", {"task": stream}
    value.function = lambda key: lambda *args: None
    value.trials, value.overlap_cache = None, None
    value.probe_baselines, value.probe_seconds = None, 0
    value.communication_reserve_bytes = 16
    return value, calls, used_buffers


@pytest.mark.parametrize("peer_timeout", [False, True])
def test_admission_precedes_single_buffer_and_warmup_without_route_cache_flushes(
    monkeypatch,
    peer_timeout,
):
    value, calls, used_buffers = _session(monkeypatch, peer_timeout=peer_timeout)
    value.measure("task", ())
    assert calls == [
        "clear",
        ("buffer", 128),
        "warm",
        ("probe", 64),
        ("probe", 128),
        "close",
    ]
    assert len(used_buffers) == 2 and used_buffers[0] is used_buffers[1]
    measurement = value.measurements.tasks["task"]
    assert len(measurement.overlap_costs) == (0 if peer_timeout else 2)
    rows = measurement.metadata["overlap_calibration"]["observations"]
    assert sum(row["status"] == "insufficient_device_memory" for row in rows) == 1


@pytest.mark.parametrize("fail", ["buffer", "warmup", "peer", "all"])
def test_probe_oom_skips_only_sizes_that_cannot_fit(monkeypatch, fail):
    session, calls, _ = _session(monkeypatch, fail=fail)
    session.measure("task", ())
    measurement = session.measurements.tasks["task"]
    rows = measurement.metadata["overlap_calibration"]["observations"]
    skipped = [r["bytes"] for r in rows if r["status"] == "insufficient_device_memory"]
    assert sorted(skipped) == ([64, 128, 144] if fail == "all" else [128, 144])
    assert [v[0] for v in calls if isinstance(v, tuple)] == (
        ["buffer", "buffer"] if fail == "all" else ["buffer", "buffer", "probe"]
    )
    assert calls.count("close") == (1 if fail == "buffer" else 2)
    if fail != "buffer":
        assert calls.index("sync") < calls.index("close") < calls.index(("buffer", 64))
    if fail != "all":
        assert calls[-2:] == [("probe", 64), "close"]
        assert len(measurement.overlap_costs) == 1
    else:
        assert not measurement.overlap_costs


def test_probe_warmup_errors_other_than_oom_remain_fatal(monkeypatch):
    session, calls, _ = _session(monkeypatch, fail="other")
    with pytest.raises(RuntimeError, match="kernel failed"):
        session.measure("task", ())
    assert calls == ["clear", ("buffer", 128), "warm", "close"]


def test_timed_probe_oom_is_not_retried(monkeypatch):
    session, calls, _ = _session(monkeypatch)

    def fail_trial(*args, **kwargs):
        raise torch.OutOfMemoryError("timed trial")

    monkeypatch.setattr(overlap, "measure_route", fail_trial)
    with pytest.raises(torch.OutOfMemoryError, match="timed trial"):
        session.measure("task", ())
    assert calls == ["clear", ("buffer", 128), "warm", "close"]
