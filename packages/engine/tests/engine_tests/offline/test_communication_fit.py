from contextlib import nullcontext

import pytest

from localmotion.communication import host
from localmotion.communication.fitting import fit_concurrent_copy_rate, fit_copy_cost
from localmotion.task.measurement_options import MeasurementOptions


def test_recovers_startup_and_payload_rate():
    samples = [(size, 4e-6 + size / 25e9) for size in (1024, 1 << 20, 64 << 20)]
    rate, latency, error = fit_copy_cost(samples)
    assert rate == pytest.approx(25e9)
    assert latency == pytest.approx(4e-6)
    assert error < 1e-15


def test_no_negative_latency_from_noisy_measurements():
    rate, latency, error = fit_copy_cost([(1 << 20, 20e-6), (64 << 20, 3e-3)])
    assert latency == 0
    assert rate > 0
    assert error > 0


@pytest.mark.parametrize(
    "samples",
    [
        [(1024, 1e-6)],
        [(1024, 1e-6), (1024, 2e-6)],
        [(1024, 1e-6), (2048, 0)],
        [(1024, 2e-6), (2048, 1e-6)],
    ],
)
def test_refuses_unusable_samples(samples):
    with pytest.raises(ValueError):
        fit_copy_cost(samples)


@pytest.mark.parametrize("outer", [0, 1])
def test_paired_copy_fit_excludes_startup_solo_prefix_and_tail(monkeypatch, outer):
    # The outer payload runs [1,7], the inner [2,6]. Either lane can be
    # first. Each moves 320 bytes, including 2 * 64 solo bytes on the outer.
    class Probe:
        def __init__(self, size, device):
            pass

        def sample(self, size, directions):
            if len(directions) == 1:
                seconds = 0.5 + size / 64 if directions[0] == outer else 1 + size / 128
                return ((0, seconds),)
            return tuple((0.5, 7) if i == outer else (1, 6) for i in directions)

    monkeypatch.setattr(host, "CopyProbe", Probe)
    monkeypatch.setattr(host.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(host.torch.cuda, "get_device_name", lambda device: "test")
    info = host.measure_host_copies(
        device="cuda",
        sizes=(160, 320),
        options=MeasurementOptions(conditioning_seconds=0, measurement_seconds=0),
    )
    rates = (
        info.fetch_concurrent_bytes_per_second,
        info.evict_concurrent_bytes_per_second,
    )
    assert rates[outer] == pytest.approx(48)
    assert rates[1 - outer] == pytest.approx(80)
    for row in info.metadata["observations"][-2:]:
        assert row["fit"] == "overlap"
        assert row["overlap_samples"] == row["samples"]
        assert row["overlap_seconds"] == pytest.approx(4)


def test_paired_fit_uses_matching_windows_and_rejects_an_isolated_outlier():
    # Each good repetition sends 300 bytes at 50 B/s shared and 100 B/s solo.
    # The last repetition has no overlap and must not skew the estimate.
    windows = [(0, 6), (1, 6), (1, 5.5), (0, 3)]
    rate, count, fit = fit_concurrent_copy_rate(300, 100, windows, [6, 4, 3, 0])
    assert (rate, count, fit) == (50, 3, "overlap")


@pytest.mark.parametrize("overlaps", [[0, 0], [1, 4], [0.01, 0.01]])
def test_unreliable_overlap_keeps_bounded_whole_window_rate(overlaps):
    rate, _, fit = fit_concurrent_copy_rate(300, 100, [(0, 4)] * 2, overlaps)
    assert (rate, fit) == (75, "whole_window")


def test_noise_cannot_make_concurrent_copy_faster_than_solo():
    rate, _, _ = fit_concurrent_copy_rate(320, 100, [(0, 3)], [3])
    assert rate == 100
    with pytest.raises(ValueError, match="startup"):
        fit_concurrent_copy_rate(320, 100, [(1, 0.9)], [0])
