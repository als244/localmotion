"""Measure requested collectives with identical repetition decisions on peers."""

from collections.abc import Mapping
from statistics import median
from typing import Any

import torch

from localmotion.diagnostics.progress import event, phase
from localmotion.measurement.timing import collect_timing_samples, condition_task
from localmotion.task.measurement_options import MeasurementOptions

from .binding.groups import GroupBindings
from .memory_measurement import measure_memory
from .probe import CollectiveProbe
from .requests import CollectiveRequest


def concurrent_probes(
    requests: tuple[CollectiveRequest, ...], world_size: int
) -> tuple[tuple[CollectiveRequest, ...], ...]:
    """Batch a uniform partition once, preserving each group's shard order.

    Requests are the union over all candidates. If two layouts of the same
    shape disagree on membership, do not mix their participants in a trial.
    Incomplete explicit probes keep their own membership as well.
    """
    by_shape: dict[tuple[str, int, str, bool | None, int], list[CollectiveRequest]] = {}
    for r in requests:
        key = r.operation, r.tensor_bytes, r.dtype, r.inplace, len(r.ranks)
        by_shape.setdefault(key, []).append(r)
    result = []
    for rows in by_shape.values():
        ranks = [rank for r in rows for rank in r.ranks]
        if len(rows[0].ranks) > 1 and sorted(ranks) == list(range(world_size)):
            result.append(tuple(rows))
        else:
            result.extend((r,) for r in rows)
    return tuple(result)


def measure_collectives(
    requests: tuple[CollectiveRequest, ...],
    *,
    device: torch.device,
    setup: Mapping[str, Any],
    options: MeasurementOptions,
    bindings: GroupBindings | None,
    backend_setup: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Measure the actual simultaneous groups and preserve per-group evidence."""
    topology = {"node0": (0,)} if bindings is None else bindings.topology
    batches = concurrent_probes(requests, sum(map(len, topology.values())))
    results: dict[CollectiveRequest, dict[str, Any]] = {}
    for index, batch in enumerate(batches, 1):
        first = batch[0]
        if len(first.ranks) == 1:
            results[first] = dict(
                duration_seconds=0.0,
                source="identity",
                memory={"workspace_bytes": 0, "memory_kind": "static"},
            )
            continue
        if bindings is None:
            raise ValueError("collective measurement needs bound distributed workers")
        with phase(
            f"Collective {index}/{len(batches)} · {first.operation} · "
            f"{first.tensor_bytes / (1 << 20):,.2f} MiB · "
            f"{len(batch)} x {len(first.ranks)} ranks"
        ):
            observations = _measure(batch, device, options, bindings)
            for request in batch:
                peers = [
                    row for row in observations if row["logical_rank"] in request.ranks
                ]
                results[request] = _group_result(peers, batch, device)
            slowest = max(results[r]["duration_seconds"] for r in batch)
            event(f"Measured duration: {slowest * 1e3:,.3f} ms")
    return tuple(
        {
            **request.to_dict(),
            **results[request],
            "setup": dict(setup),
            "topology": topology,
            "backend_setup": dict(backend_setup or {}),
        }
        for request in requests
    )


def _measure(
    batch: tuple[CollectiveRequest, ...],
    device: torch.device,
    options: MeasurementOptions,
    bindings: GroupBindings,
) -> list[dict[str, Any]]:
    request = next((r for r in batch if bindings.logical_rank in r.ranks), None)
    active = request is not None
    probe, failure = None, None
    try:
        if request is not None:
            probe = CollectiveProbe(
                request, bindings.for_members(request.ranks), device
            )
    except Exception as error:
        failure = str(error)
    bindings.check(failure)  # An allocation failure must reach nonmembers too.

    def sample() -> int:
        return 0 if probe is None else probe.sample()

    def decide(needed: bool, allowed: bool) -> bool:
        return bindings.continue_sampling(needed and active, allowed or not active)

    condition_task(sample, options=options, continue_while=decide)
    timing = collect_timing_samples(sample, options=options, continue_while=decide)
    memory = measure_memory(probe, device, bindings)
    zero, failure = None, None
    try:
        zero = None if probe is None else probe.zero_seconds()
    except Exception as error:
        failure = str(error)
    bindings.check(failure)
    local = (
        None
        if not active
        else {
            "logical_rank": bindings.logical_rank,
            "duration_seconds": median(timing.samples) / 1e9,
            "samples": len(timing.samples),
            "target_met": timing.window.target_met,
            "limit": timing.window.limit,
            "relative_mad": timing.relative_mad,
            "half_drift": timing.half_drift,
            "memory": memory,
            "zero_duration_seconds": zero,
        }
    )
    return sorted(
        (row for row in bindings.gather(local) if row is not None),
        key=lambda row: row["logical_rank"],
    )


def _group_result(
    peers: list[dict[str, Any]],
    batch: tuple[CollectiveRequest, ...],
    device: torch.device,
) -> dict[str, Any]:
    memory_rows = [
        {"logical_rank": row["logical_rank"], **row["memory"]} for row in peers
    ]
    complete = all(row["memory_kind"] == "measured" for row in memory_rows)
    return {
        "duration_seconds": max(row["duration_seconds"] for row in peers),
        "source": "maximum of participant median completion times",
        "backend": "nccl" if device.type == "cuda" else "gloo",
        "per_rank": peers,
        "zero_duration_seconds": max(
            (
                row["zero_duration_seconds"]
                for row in peers
                if row["zero_duration_seconds"] is not None
            ),
            default=None,
        ),
        "scope": "concurrent disjoint groups" if len(batch) > 1 else "single group",
        "concurrent_groups": [list(r.ranks) for r in batch],
        "memory": {
            "memory_kind": "measured" if complete else "unresolved",
            "workspace_bytes": (
                max(row["workspace_bytes"] for row in memory_rows) if complete else None
            ),
            "per_rank": memory_rows,
        },
    }
