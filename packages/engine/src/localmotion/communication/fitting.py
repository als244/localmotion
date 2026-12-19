"""Fit startup, solo bandwidth and progress during overlapping transfers."""

from collections.abc import Sequence
from math import isfinite, sqrt
from statistics import median

Interval = tuple[float, float]


def overlap_seconds(*intervals: Interval) -> float:
    return max(0.0, min(b for _, b in intervals) - max(a for a, _ in intervals))


def overlap_progress(work: float, known: float, exposure: float) -> float | None:
    """Solve work = known progress + relative rate * exposure at full speed."""
    # A short intersection amplifies noise. Ignore implausible observations
    # and never infer a speedup from interference.
    if exposure <= 0 or exposure < 0.25 * work:
        return None
    rate = (work - known) / exposure
    return min(rate, 1.0) if 0 < rate <= 1.25 else None


def fit_concurrent_copy_rate(
    size: int,
    solo: float,
    payloads: Sequence[Interval],
    overlaps: Sequence[float],
) -> tuple[float, int, str]:
    """Return concurrent bytes/s, usable sample count and estimation method."""
    # Fit before taking the median. Start order and the last lane to finish
    # can differ between repetitions. Both the prefix and tail run solo.
    durations = [end - start for start, end in payloads]
    elapsed = median(durations)
    if elapsed <= 0:
        raise ValueError("inconsistent copy startup fit; retry with larger sizes")
    rates = []
    for duration, both in zip(durations, overlaps, strict=True):
        # When solo bytes outnumber shared bytes, subtracting them amplifies
        # the relative error of the solo bandwidth estimate.
        alone = solo * (duration - both)
        if alone > size / 2:
            continue
        progress = overlap_progress(size, alone, solo * both)
        if progress is not None:
            rates.append(solo * progress)
    if 2 * len(rates) > len(durations):
        return median(rates), len(rates), "overlap"
    # Small probes can finish before the other stream starts. Retain the
    # bounded whole-window estimate when a reliable split is impossible.
    return min(solo, size / elapsed), len(rates), "whole_window"


def fit_copy_cost(samples: Sequence[tuple[int, float]]) -> tuple[float, float, float]:
    """Return bandwidth, latency and RMS fit error, in bytes/seconds units."""
    if len(samples) < 2 or len({size for size, _ in samples}) < 2:
        raise ValueError("copy calibration needs at least two distinct sizes")
    if any(
        type(size) is not int or size <= 0 or not isfinite(time) or time <= 0
        for size, time in samples
    ):
        raise ValueError("copy measurements must have positive sizes and durations")
    # Scale bytes before fitting to avoid poorly conditioned normal equations.
    scale = max(size for size, _ in samples)
    x = [size / scale for size, _ in samples]
    y = [time for _, time in samples]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum(
        (a - mx) ** 2 for a in x
    )
    if slope <= 0:
        raise ValueError("copy timings do not increase with size; retry calibration")
    latency = my - slope * mx
    if latency < 0:
        latency = 0.0
        slope = sum(a * b for a, b in zip(x, y, strict=True)) / sum(a * a for a in x)
    error = sqrt(
        sum((b - latency - slope * a) ** 2 for a, b in zip(x, y, strict=True)) / len(x)
    )
    return scale / slope, latency, error
