"""Compact transfer-rate evidence for a worker's plan and runtime reports."""

from collections.abc import Mapping
from typing import Any

from localmotion.communication.info import CommunicationInfo


def bandwidth_details(info: CommunicationInfo, rank: int | None) -> dict[str, Any]:
    """Keep copy rates and comparable collective measurements on their own scales."""
    estimated = info.metadata.get("timing_kind") == "estimated"
    observed_copies = info.metadata.get("observations") or info.metadata.get("per_rank")
    copies = {
        direction: {
            "solo": getattr(info, f"{direction}_bytes_per_second"),
            "bidirectional": getattr(info, f"{direction}_concurrent_bytes_per_second"),
        }
        for direction in ("fetch", "evict")
    }
    links = {
        scope: rate
        for scope in ("scale_up", "scale_out")
        if (rate := getattr(info, f"{scope}_bytes_per_second")) is not None
    }

    # Group only like operations. At the largest timed payload, keep the
    # range across matching observations (e.g. in-place and out-of-place).
    samples: dict[tuple[str, str, int], tuple[int, float, float]] = {}
    for sample in info.measurements:
        members = set(sample["ranks"])
        size = sample["tensor_bytes"]
        if len(members) < 2 or not size or (rank is not None and rank not in members):
            continue
        if sample.get("backend_setup", {}) != info.metadata.get("backend_setup", {}):
            continue
        duration = sample.get("duration_seconds")
        if estimated:
            # A planning scenario may reprice the top-level duration. Its
            # original observations still carry each participant's timing.
            peers = {
                p["logical_rank"]: p["duration_seconds"]
                for p in sample.get("per_rank", ())
                if p.get("duration_seconds") is not None
            }
            duration = (
                max(peers.values())
                if peers.keys() == members
                else sample.get("measured_duration_seconds")
            )
        if duration is None or duration <= 0:
            continue
        nodes = {
            node
            for node, ranks in sample["topology"].items()
            if not members.isdisjoint(ranks)
        }
        if len(nodes) == 1:
            scope = "scale_up"
        elif len(nodes) == len(members):
            scope = "scale_out"
        else:
            scope = "mixed"
        key = (scope, sample["operation"], len(members))
        rate = size / duration
        previous = samples.get(key)
        if previous is None or size > previous[0]:
            samples[key] = (size, rate, rate)
        elif size == previous[0]:
            samples[key] = (size, min(rate, previous[1]), max(rate, previous[2]))

    return {
        "copies": copies,
        "copy_source": "measured" if observed_copies and not estimated else "planned",
        "links": links,
        "collectives": [
            {
                "scope": scope,
                "operation": op,
                "ranks": count,
                "payload_bytes": size,
                "min_bytes_per_second": low,
                "max_bytes_per_second": high,
            }
            for (scope, op, count), (size, low, high) in samples.items()
        ],
    }


def timing_assumptions(settings: Mapping[str, Any]) -> list[str]:
    """Display the same portable, explicit timing assumptions in both reports."""

    def label(key: str, value: Any) -> str:
        if key.endswith("_gib_per_second"):
            title = key.removesuffix("_gib_per_second").replace("_", " ")
            return f"{title} {value:g} GiB/s"
        if key.endswith("_latency_seconds"):
            return (
                f"{key.removesuffix('_seconds').replace('_', ' ')} {value * 1e6:g} µs"
            )
        if isinstance(value, str):
            return value.replace("_", " ")
        if key in {"min_bytes", "max_bytes", "group_size"}:
            return f"{key.replace('_', ' ')} {value:,}"
        return f"{key.replace('_', ' ')} {value:.2%}"

    policy = (
        "Fill gaps in measured timings"
        if settings.get("mode") == "missing"
        else "Override matching timings"
    )
    rows = [policy + ". Other rates retain their calibration."]
    links = [
        label(k, v)
        for k, v in settings.items()
        if k not in {"name", "overlap", "mode"} and v is not None
    ]
    if links:
        rows.append(" · ".join(links))
    for rule in settings.get("overlap", ()):
        rows.append(" · ".join(label(k, v) for k, v in rule.items()))
    return rows
