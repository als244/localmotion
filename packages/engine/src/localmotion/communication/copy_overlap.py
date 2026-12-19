"""Bounded host-copy versus collective calibration on the measured routes."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Any

import torch

from localmotion.diagnostics.progress import event
from localmotion.ir import CopyOverlapRates

from .binding.groups import GroupBindings
from .copies import CopyProbe
from .fitting import Interval, overlap_progress, overlap_seconds
from .info import CommunicationInfo
from .measure_collectives import concurrent_probes
from .probe import CollectiveProbe
from .requests import CollectiveRequest

# Sample bulk traffic only. Do not extrapolate streaming contention to
# latency-dominated messages, small explicit copy probes or identity groups.
_MIN_PAYLOAD = 16 << 20
_LANES = ("fetch", "evict")
_MODES = ((0,), (1,), (0, 1))


@dataclass(frozen=True)
class Trial:
    """Device event intervals in seconds, on one clock."""

    collective: Interval
    copies: dict[str, Interval]
    sizes: dict[str, int]


def progress(
    trial: Trial,
    solo_seconds: float,
    host: CommunicationInfo,
    single: dict[str, float],
) -> dict[str, float | None]:
    """Account for staggered starts and tails, including two-way copies."""
    comm = trial.collective
    both = len(trial.copies) == 2
    joint = overlap_seconds(comm, *trial.copies.values())
    known = overlap_seconds(comm) - joint
    rates = {}
    for lane, window in trial.copies.items():
        shared = overlap_seconds(comm, window)
        solo = getattr(host, f"{lane}_bytes_per_second")
        if both:
            # Outside the three-way interval a collective may still contend
            # with just one copy. Use that pair's previously measured rates.
            two = overlap_seconds(*trial.copies.values())
            concurrent = getattr(host, f"{lane}_concurrent_bytes_per_second")
            known -= (shared - joint) * (1 - single["during_" + lane])
            done = solo * (
                overlap_seconds(window) - two - (shared - joint) * (1 - single[lane])
            ) + concurrent * (two - joint)
            rate, name = concurrent, "concurrent_" + lane
        else:
            done = solo * (overlap_seconds(window) - shared)
            rate, name = solo, lane
        rates[name] = overlap_progress(trial.sizes[lane], done, joint * rate)
    key = "during_both" if both else "during_" + next(iter(trial.copies))
    rates[key] = overlap_progress(solo_seconds, known, joint)
    return rates


def _trial(
    probe: CollectiveProbe,
    copies: CopyProbe,
    bursts: dict[int, tuple[int, int]],
) -> Trial:
    def enqueue() -> None:
        # After the collective input reset, before the start of timed work.
        copies.ready.record()
        for index, (size, count) in bursts.items():
            copies.enqueue(size, index, count)

    probe.sample(enqueue)

    def stamp(e: torch.cuda.Event) -> float:
        return float(copies.ready.elapsed_time(e)) / 1000

    intervals = {_LANES[i]: copies.interval(i) for i in bursts}
    return Trial(
        (stamp(probe.start), stamp(probe.end)),
        intervals,
        {_LANES[i]: size * count for i, (size, count) in bursts.items()},
    )


def _burst(seconds: float, bandwidth: float, capacity: int) -> tuple[int, int]:
    # Aim to finish together. Reuse the same bounded buffer for long collectives.
    size = max(1 << 20, round(seconds * bandwidth))
    count = min(128, math.ceil(size / capacity))
    return min(capacity, math.ceil(size / count)), count


def _paired(
    batch: tuple[CollectiveRequest, ...],
    bindings: GroupBindings,
    host: CommunicationInfo,
    device: torch.device,
    capacity: int,
    reference: dict[int, float],
    repeats: int,
) -> list[dict[str, Any]]:
    rank = bindings.logical_rank
    request = next((r for r in batch if rank in r.ranks), None)
    probe, copies, failure = None, None, None
    try:
        if request is not None:
            probe = CollectiveProbe(
                request, bindings.for_members(request.ranks), device
            )
            copies = CopyProbe(capacity, device)
    except Exception as error:
        failure = str(error)
    bindings.check(failure)
    samples: dict[str, list[float]] = defaultdict(list)
    rates: dict[str, float] = {}
    for mode in _MODES:
        bursts = {}
        if request is not None:
            for index in mode:
                prefix = _LANES[index] + ("_concurrent" if len(mode) == 2 else "")
                bursts[index] = _burst(
                    reference[rank],
                    getattr(host, prefix + "_bytes_per_second"),
                    capacity,
                )
        for _ in range(repeats):
            bindings.rendezvous()
            if probe is None or copies is None:
                continue
            obs = _trial(probe, copies, bursts)
            for key, value in progress(obs, reference[rank], host, rates).items():
                if value is not None:
                    samples[key].append(value)
        # Keep each direction independently. Missing or unsupported pairs
        # have no effect on the simulator.
        rates = CopyOverlapRates(
            **{k: median(v) for k, v in samples.items() if len(v) * 2 > repeats}
        ).to_dict()
    local = (
        None
        if request is None
        else {
            "logical_rank": rank,
            "samples": dict(samples),
            "rates": rates,
        }
    )
    return [r for r in bindings.gather(local) if r is not None]


def measure_copy_overlap(
    requests: tuple[CollectiveRequest, ...],
    measurements: tuple[dict[str, Any], ...],
    bindings: GroupBindings,
    host: CommunicationInfo,
    device: torch.device,
    capacity: int,
    maximum_samples: int,
) -> None:
    """Annotate measured bulk sizes using one probe per simultaneous route."""
    if capacity < _MIN_PAYLOAD:
        return
    rows = dict(zip(requests, measurements, strict=True))
    families = defaultdict(list)
    for batch in concurrent_probes(requests, sum(map(len, bindings.topology.values()))):
        first = batch[0]
        if first.tensor_bytes >= _MIN_PAYLOAD and len(first.ranks) > 1:
            key = (
                first.operation,
                first.dtype,
                first.inplace,
                tuple(r.ranks for r in batch),
            )
            families[key].append(batch)
    for batches in families.values():
        batch = max(batches, key=lambda b: b[0].tensor_bytes)
        reference = {
            row["logical_rank"]: row["duration_seconds"]
            for request in batch
            for row in rows[request]["per_rank"]
        }
        # Reuse the isolated probes' conditioning and timing baseline.
        repeats = min(maximum_samples, 3 if max(reference.values()) < 0.03 else 1)
        per_rank = _paired(
            batch, bindings, host, device, min(capacity, 64 << 20), reference, repeats
        )
        for i, request in enumerate(batch):
            peers = [r for r in per_rank if r["logical_rank"] in request.ranks]
            # Fit ratios within ranks, then use their median. Isolated costs
            # already include the slowest participant in the group.
            rates = {
                key: median(r["rates"][key] for r in peers) for key in peers[0]["rates"]
            }
            for family in batches:
                row = rows[family[i]]
                row["copy_overlap"] = rates
                row["copy_overlap_probe_bytes"] = request.tensor_bytes
            rows[request]["copy_overlap_trials"] = peers
        event(
            f"Copy overlap: {batch[0].operation} · "
            f"{len(batch)} x {len(batch[0].ranks)} ranks"
        )
