"""Price compound transfers without changing their runtime execution boundaries."""

from dataclasses import replace

from localmotion.artifacts.program import Program
from localmotion.communication import CommunicationInfo
from localmotion.communication.collectives import CollectiveCost, matching_measurements
from localmotion.communication.overlap import timing_class
from localmotion.communication.requests import CollectiveRequest
from localmotion.communication.task_costs import task_collective_cost
from localmotion.communication.transfers import transfer_collectives
from localmotion.ir import CopyOverlapRates, LocalMotionProgram, TransferPhase
from localmotion.planning._record_cache import PlanningRecords, planning_records


def host_phases(
    info: CommunicationInfo,
    direction: str,
    size: int,
    records: PlanningRecords | None = None,
) -> tuple[TransferPhase, ...]:
    records = records or planning_records()
    latency = round(getattr(info, f"{direction}_latency_seconds") * 1e9)
    return (
        ()
        if not latency
        else (
            records.phase(
                "timed",
                duration_ns=latency,
                resource=f"host_{direction}",
                timing_class="host_latency",
            ),
        )
    ) + (records.phase("copy", bytes=size),)


def _combined_overlap(costs: list[CollectiveCost]) -> CopyOverlapRates | None:
    """A scatter and any replica sum share one uninterrupted resource phase.

    Preserve their total elapsed time and copy progress under each steady
    copy pattern. Uncalibrated parts of the chain run at the isolated rate.
    """
    if len(costs) == 1:
        return costs[0].copy_overlap
    total = sum(c.duration_seconds for c in costs)
    if not total or not any(c.copy_overlap for c in costs):
        return None
    rates = [c.copy_overlap or CopyOverlapRates() for c in costs]
    result = {}
    for phase, lanes in (
        ("during_fetch", ("fetch",)),
        ("during_evict", ("evict",)),
        ("during_both", ("concurrent_fetch", "concurrent_evict")),
    ):
        times = [
            c.duration_seconds / getattr(r, phase)
            for c, r in zip(costs, rates, strict=True)
        ]
        elapsed = sum(times)
        result[phase] = total / elapsed
        for lane in lanes:
            result[lane] = (
                sum(t * getattr(r, lane) for t, r in zip(times, rates, strict=True))
                / elapsed
            )
    return CopyOverlapRates(**result)


def communication_transfers(
    source: Program, costed: LocalMotionProgram, info: CommunicationInfo
) -> LocalMotionProgram:
    records = planning_records()
    weights = source.bindings.get("weight_shards", {})
    gradients = source.bindings.get("gradient_shards", {})
    views = source.bindings.get("optimizer_spill_sources", {})
    requests = transfer_collectives(source.bindings)
    aliases = []
    for alias in costed.alias_groups:
        if alias.mapped_backing is not None:
            aliases.append(alias)
            continue
        key = alias.alias_group_id
        record = weights.get(key, gradients.get(key))
        if key in views:
            # The canonical weight already pays for this persistent host range.
            # Both directions still move all bytes of the local device tensor.
            if weights[views[key]]["shard_bytes"] != alias.size_bytes:
                raise ValueError("optimizer view disagrees with stored weight shard")
            alias = replace(
                alias,
                transfer=records.transfer(
                    0,
                    host_phases(info, "fetch", alias.size_bytes, records),
                    host_phases(info, "evict", alias.size_bytes, records),
                ),
            )
        elif record is None:
            # A plain copy can finish before the preceding weight's gather.
            # Keep its physical interval separate from its FIFO readiness.
            if (
                info.fetch_latency_seconds
                or info.evict_latency_seconds
                or (weights and alias.transfer is None)
            ):
                alias = replace(
                    alias,
                    transfer=records.transfer(
                        alias.size_bytes,
                        host_phases(info, "fetch", alias.size_bytes, records),
                        host_phases(info, "evict", alias.size_bytes, records),
                    ),
                )
        else:
            if alias.size_bytes != record["padded_bytes"]:
                raise ValueError("shard geometry disagrees with execution storage")
            costs = []
            for operation in dict.fromkeys(r.operation for r in requests[key]):
                family = tuple(r for r in requests[key] if r.operation == operation)
                cost = task_collective_cost(family, info, source.setup)
                costs.append((operation, cost))
            # The runtime callback holds one ordered collective slot for the
            # entire reduction (scatter, then optional cross-replica sum).
            phases = (
                records.phase(
                    "timed",
                    bytes=sum(cost.transfer_bytes for _, cost in costs),
                    duration_ns=round(
                        sum(cost.duration_seconds for _, cost in costs) * 1e9
                    ),
                    resource="sharded_collectives",
                    submission_ordered=True,
                    pipelined=key in weights,
                    timing_class=timing_class(requests[key], info),
                    copy_overlap=_combined_overlap([cost for _, cost in costs]),
                ),
            )
            size = record["shard_bytes"]
            fetch = host_phases(info, "fetch", size, records)
            evict = host_phases(info, "evict", size, records)
            if key in gradients:
                fetch = (_gradient_zero(source, info, requests[key], records), *fetch)
                evict = (*phases, *evict)
            else:
                fetch = (*fetch, *phases)
            alias = replace(alias, transfer=records.transfer(size, fetch, evict))
        aliases.append(alias)
    return replace(costed, alias_groups=tuple(aliases))


def _gradient_zero(
    program: Program,
    info: CommunicationInfo,
    requests: tuple[CollectiveRequest, ...],
    records: PlanningRecords,
) -> TransferPhase:
    """Restore sparse ownership into an otherwise zeroed execution accumulator.

    Calibration records the full-buffer zero separately from reduction timing,
    beside a reduce-scatter. A gradient kept whole has only its all-reduce,
    over the same full buffer. Without an observation, use the host-fetch rate
    as an explicit conservative bandwidth estimate, never silently model the
    initialization as free.
    """
    durations, measured = [], True
    zeroed = [r for r in requests if r.operation == "reduce_scatter"] or [
        r for r in requests if r.operation == "all_reduce"
    ]
    for request in zeroed:
        rows = matching_measurements(
            info,
            {
                **request.to_dict(),
                "setup": program.setup,
                "topology": info.topology,
            },
        )
        duration = next(
            (
                row["zero_duration_seconds"]
                for row in rows
                if row.get("zero_duration_seconds") is not None
            ),
            None,
        )
        measured &= duration is not None
        durations.append(
            duration
            if duration is not None
            else request.tensor_bytes / info.fetch_bytes_per_second
        )
    return records.phase(
        "timed",
        duration_ns=round(max(durations) * 1e9),
        resource="gradient_zero",
        timing_class="zero_measurement" if measured else "zero_host_rate_estimate",
    )
