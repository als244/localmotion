"""Optional GPU communication calibration, independent of execution pools."""

from datetime import UTC, datetime
from statistics import median
from typing import Any

import torch

from localmotion.measurement.timing import collect_timing_samples, condition_task
from localmotion.task.measurement_options import MeasurementOptions

from .binding.groups import GroupBindings
from .copies import CopyProbe
from .fitting import Interval, fit_concurrent_copy_rate, fit_copy_cost, overlap_seconds
from .info import CommunicationInfo


def _measure(
    probe: CopyProbe,
    size: int,
    directions: tuple[int, ...],
    options: MeasurementOptions,
    bindings: GroupBindings | None,
) -> tuple[list[dict[str, Any]], list[tuple[Interval, ...]]]:
    samples: list[tuple[Interval, ...]] = []

    def sample() -> int:
        windows = probe.sample(size, directions)
        samples.append(windows)
        return round(max(end - start for start, end in windows) * 1e9)

    decide = None if bindings is None else bindings.continue_sampling
    condition_task(sample, options=options, continue_while=decide)
    samples.clear()
    timing = collect_timing_samples(sample, options=options, continue_while=decide)
    by_lane = list(zip(*samples, strict=True))
    observations = [
        {
            "direction": ("fetch", "evict")[direction],
            "bytes": size,
            "concurrent": len(directions) > 1,
            "duration_seconds": median(end - start for start, end in windows),
            "samples": len(samples),
            "target_met": timing.window.target_met,
            "limit": timing.window.limit,
            "relative_mad": timing.relative_mad,
            "half_drift": timing.half_drift,
        }
        for direction, windows in zip(directions, by_lane, strict=True)
    ]
    return observations, by_lane


def measure_host_copies(
    *,
    device: torch.device,
    sizes: tuple[int, ...],
    options: MeasurementOptions,
    bindings: GroupBindings | None = None,
) -> CommunicationInfo:
    """Fit local host-copy rates, with coordinated repetitions when distributed."""
    target = device
    with torch.cuda.device(target), torch.no_grad():
        probe, failure = None, None
        try:
            probe = CopyProbe(sizes[-1], target)
        except Exception as error:
            if bindings is None:
                raise
            failure = str(error)
        if bindings is not None:
            bindings.check(failure)
        assert probe is not None
        observations = []
        for index in range(2):
            for size in sizes:
                rows, _ = _measure(probe, size, (index,), options, bindings)
                observations.extend(rows)
        paired, samples = _measure(probe, sizes[-1], (0, 1), options, bindings)
    del probe  # Release copy buffers before allocating any collective buffers.
    values: dict[str, Any] = {}
    errors = {}
    payloads = []
    for observation, windows in zip(paired, samples, strict=True):
        direction = observation["direction"]
        rate, latency, fit_error = fit_copy_cost(
            [
                (row["bytes"], row["duration_seconds"])
                for row in observations
                if row["direction"] == direction
            ]
        )
        values[f"{direction}_bytes_per_second"] = rate
        values[f"{direction}_latency_seconds"] = latency
        errors[direction] = fit_error
        payloads.append([(start + latency, end) for start, end in windows])
    overlaps = [overlap_seconds(*pair) for pair in zip(*payloads, strict=True)]
    for observation, payload in zip(paired, payloads, strict=True):
        direction = observation["direction"]
        rate, count, fit = fit_concurrent_copy_rate(
            sizes[-1], values[f"{direction}_bytes_per_second"], payload, overlaps
        )
        values[f"{direction}_concurrent_bytes_per_second"] = rate
        observation["overlap_seconds"] = median(overlaps)
        observation["overlap_samples"] = count
        observation["fit"] = fit
    return CommunicationInfo(
        **values,
        metadata={
            "source": "ordinary CUDA event measurements of pinned-host copies",
            "spill_kind": "pinned_host",
            "measured_at": datetime.now(UTC).isoformat(),
            "device": str(target),
            "gpu": torch.cuda.get_device_name(target),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "observations": observations + paired,
            "fit": "startup + bytes / bandwidth, paired payloads at largest size",
            "fit_rms_error_seconds": errors,
            "scope": "one GPU; the measuring process's host placement",
        },
    )
