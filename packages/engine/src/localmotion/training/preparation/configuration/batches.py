"""Compose update schedules from the physical input shapes measured by Measure."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from math import ceil

from localmotion.errors import PlanInfeasibleError
from localmotion_client import BatchConfig, BuildCandidates
from localmotion_client._records import number
from localmotion_client.inputs.coverage_bounds import input_bounds
from localmotion_client.inputs.shapes import PackingSchedule
from localmotion_client.protocol.inputs import InputSchema
from localmotion_client.protocol.preparation import CaptureGeometry

from .expansion import ExpandedPreparation, ScheduleCandidate


def build_geometry(
    schema: InputSchema,
    partitions: int,
    candidates: BuildCandidates,
    worker_candidates: Sequence[BuildCandidates] = (),
) -> CaptureGeometry:
    """Bound one capture round from local shapes, before an update size exists."""
    local = candidates.microbatch_limits
    capacities = {cap.name: cap for cap in schema.capacities}
    if unknown := local.keys() - capacities.keys():
        raise ValueError(f"unknown microbatch limits: {sorted(unknown)}")
    sizes = [
        size
        for group in (candidates, *worker_candidates)
        for size in (
            group.microbatch_sizes or [c.microbatch_size for c in group.cases or ()]
        )
    ]
    if not sizes:
        raise ValueError("Build requires microbatch_sizes or explicit BuildCase shapes")
    if any(
        group.microbatch_limits and group.microbatch_limits != local
        for group in worker_candidates
    ):
        raise ValueError("supply shared microbatch_limits on the build candidates")
    if any(
        group.typical and group.typical != candidates.typical
        for group in worker_candidates
    ):
        raise ValueError("supply shared representative hints on the build candidates")
    additive = [
        cap for cap in capacities.values() if cap.scheduled and cap.reduction != "max"
    ]
    # A single scheduled capacity is the usual preset unit (tokens or examples).
    # Schemas with multiple units can name their bounds explicitly.
    bounds = {}
    for name, cap in capacities.items():
        if name in local:
            bound = local[name]
        elif (len(additive) == 1 and cap == additive[0]) or (
            cap.reduction == "count" and not additive
        ):
            bound = max(sizes)
        else:
            raise ValueError(
                f"Build requires microbatch_limits[{name!r}] for this input schema"
            )
        bounds[name] = bound if cap.reduction == "max" else bound * partitions
    return CaptureGeometry(
        (BatchConfig(limits=bounds, typical=candidates.typical),), (1,), local
    )


def _rounds(
    expanded: ExpandedPreparation,
) -> Iterator[tuple[ScheduleCandidate, PackingSchedule]]:
    seen = set()
    for source in expanded.candidates:
        key = source.batch, source.case
        if key not in seen:
            seen.add(key)
            yield (
                source,
                PackingSchedule(
                    "capture", [[part[0]] for part in source.schedule.partitions]
                ),
            )


def _full_count(schema: InputSchema, one: PackingSchedule, target: BatchConfig) -> int:
    scheduled = one.capacities(schema)
    counts = [
        int(number(target.limits[cap.name], cap.name) // scheduled[cap.name])
        for cap in schema.capacities
        if cap.scheduled and cap.reduction != "max" and scheduled[cap.name] > 0
    ]
    if counts:
        return min(counts)
    # Uncharged padding lets a partial final microbatch serve the record bound.
    records = input_bounds(schema, target, one.buffers[0].fields).records
    return ceil(records / sum(buf.max_datums for buf in one.buffers))


def _update_unit(schema: InputSchema) -> str | None:
    units = [
        cap.name
        for cap in schema.capacities
        if cap.scheduled and cap.reduction != "max"
    ]
    return units[0] if len(units) == 1 else None


def _supports_maxima(
    schema: InputSchema, physical: BatchConfig, target: BatchConfig
) -> bool:
    return all(
        number(target.limits[cap.name], cap.name)
        <= number(physical.limits[cap.name], cap.name)
        for cap in schema.capacities
        if cap.reduction == "max"
    )


def resolve_update_batches(
    schema: InputSchema,
    measured: Sequence[BatchConfig],
    expansions: Sequence[ExpandedPreparation],
    requested: BatchConfig | Sequence[BatchConfig],
) -> tuple[tuple[BatchConfig, ...], tuple[int, ...]]:
    """Complete execution bounds and derive traversal counts from measured rounds."""
    targets = (requested,) if isinstance(requested, BatchConfig) else requested
    if not isinstance(targets, (tuple, list)) or not 1 <= len(targets) <= 4096:
        raise ValueError(
            "global_batch requires a BatchConfig or a nonempty list of options"
        )
    caps = {c.name: c for c in schema.capacities}
    scheduled = any(cap.scheduled and cap.reduction != "max" for cap in caps.values())
    unit = _update_unit(schema)
    measured_rounds = [
        (measured[source.batch], one)
        for expansion in expansions
        for source, one in _rounds(expansion)
    ]
    counts = {1}
    resolved = []
    for target in targets:
        if not isinstance(target, BatchConfig):
            raise TypeError("global_batch must contain BatchConfig records")
        if unknown := target.limits.keys() - caps.keys():
            raise ValueError(f"unknown global_batch limits: {sorted(unknown)}")
        if target.typical:
            raise ValueError(
                "representative input hints are fixed by the saved measurement"
            )
        limits = dict(target.limits)
        for name, cap in caps.items():
            if cap.reduction == "max":
                maximum = max(
                    measured, key=lambda b: number(b.limits[name], name)
                ).limits[name]
                if name in limits and number(limits[name], name) > number(
                    maximum, name
                ):
                    raise PlanInfeasibleError(
                        f"global_batch {name} exceeds the measured microbatch "
                        f"limit {maximum}",
                        kind="global_batch",
                    )
                if name not in limits:
                    limits[name] = maximum
            elif cap.scheduled and name not in limits:
                raise ValueError(
                    f"global_batch requires the scheduled capacity {name!r}"
                )
            elif name not in limits and (not scheduled or cap.reduction != "count"):
                raise ValueError(f"global_batch requires a limit for {name!r}")
        target = BatchConfig(limits=limits)
        rounds = [
            one
            for physical, one in measured_rounds
            if _supports_maxima(schema, physical, target)
        ]
        options = [_full_count(schema, one, target) for one in rounds]
        if not any(options):
            raise PlanInfeasibleError(
                "no measured microbatch fits the requested global_batch",
                kind="global_batch",
            )
        full_rounds = [
            (count, one)
            for count, one in zip(options, rounds, strict=True)
            if count
            and (unit is None or count * one.capacities(schema)[unit] == limits[unit])
        ]
        if not full_rounds:
            raise PlanInfeasibleError(
                f"no measured microbatch can fill global_batch {limits} "
                "with whole rounds",
                kind="global_batch",
            )
        # A default record count must work for each shape being compared.
        # Using the largest can charge every candidate for unused host staging.
        for name in caps.keys() - limits.keys():
            limits[name] = min(
                n * sum(buf.max_datums for buf in one.buffers) for n, one in full_rounds
            )
        resolved.append(BatchConfig(limits=limits))
        counts.update(n for n in options if n > 0)
    return tuple(resolved), tuple(sorted(counts))


def update_schedules(
    captured: ExpandedPreparation,
    schema: InputSchema,
    geometry: CaptureGeometry,
    targets: Sequence[BatchConfig],
    counts: Sequence[int],
) -> ExpandedPreparation:
    result = []
    rounds = list(_rounds(captured))
    unit = _update_unit(schema)
    if len(rounds) * len(targets) * len(counts) > 4096:
        raise ValueError(
            "global_batch schedule expansion exceeds configured limit 4096"
        )
    for batch, target in enumerate(targets):
        for source, one in rounds:
            physical = geometry.batches[source.batch]
            if not _supports_maxima(schema, physical, target):
                continue
            maximum = _full_count(schema, one, target)
            for count in counts:
                if count > maximum:
                    continue
                if count * len(one.partitions) > 65536:
                    raise ValueError(
                        "global_batch schedule exceeds the physical buffer limit"
                    )
                label = (
                    f"batch{batch}.case{source.case}.capture{source.batch}.count{count}"
                )
                schedule = PackingSchedule(
                    label, [tuple(part) * count for part in one.partitions]
                )
                capacities = schedule.capacities(schema)
                if any(
                    total > number(target.limits[name], name)
                    for name, total in capacities.items()
                ):
                    continue
                result.append(
                    replace(
                        source,
                        batch=batch,
                        count=count,
                        schedule=schedule,
                        capture_batch=source.batch,
                        fills_global_batch=count == maximum
                        and (unit is None or capacities[unit] == target.limits[unit]),
                    )
                )
        if not any(candidate.batch == batch for candidate in result):
            raise PlanInfeasibleError(
                f"no measured microbatch fits global_batch option {batch}",
                kind="global_batch",
            )
    return ExpandedPreparation(tuple(result), ())
