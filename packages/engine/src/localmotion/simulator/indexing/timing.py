"""Project measured timing into the C simulator's immutable tables."""

from __future__ import annotations

import bisect
import ctypes
import math

from localmotion.ir import CopyOverlapRates, TaskCost, TaskOverlapCost, TransferPhase

from ..capi import NO_INDEX, CCopyOverlap, CTaskResourcePhase
from .arrays import _Arena


def interpolate_cost(
    costs: tuple[TaskOverlapCost, ...], timing_class: str, size: int
) -> tuple[float, float]:
    samples = sorted(
        (item for item in costs if item.timing_class == timing_class),
        key=lambda item: item.bytes,
    )
    if not samples:
        return 1.0, 1.0
    index = bisect.bisect_left([item.bytes for item in samples], size)
    if index == 0 or index == len(samples):
        item = samples[0] if index == 0 else samples[-1]
        return item.task_rate, item.transfer_rate
    lower, upper = samples[index - 1 : index + 1]
    # log1p keeps zero-byte latency samples defined and distinct from one byte.
    fraction = (math.log1p(size) - math.log1p(lower.bytes)) / (
        math.log1p(upper.bytes) - math.log1p(lower.bytes)
    )
    return (
        lower.task_rate + fraction * (upper.task_rate - lower.task_rate),
        lower.transfer_rate + fraction * (upper.transfer_rate - lower.transfer_rate),
    )


def timing_tables(
    measurements: tuple[TaskCost, ...],
    transfers: tuple[TransferPhase, ...],
    resources: dict[str, int],
    arena: _Arena,
) -> dict[str, object]:
    classes = {item.timing_class for p in measurements for item in p.overlap_costs}
    categories: dict[tuple[str, int, CopyOverlapRates | None], int] = {}

    def category(name: str | None, size: int, rates: CopyOverlapRates | None) -> int:
        if name is None or (name not in classes and rates is None):
            return NO_INDEX
        return categories.setdefault((name, size, rates), len(categories))

    phase_categories = [
        category(t.timing_class, t.bytes, t.copy_overlap) for t in transfers
    ]
    offsets = [0]
    phases = []
    for measurement in measurements:
        for phase in measurement.resource_phases:
            resource = (
                NO_INDEX
                if phase.resource is None
                else resources.setdefault(phase.resource, len(resources))
            )
            phase_category = category(
                phase.timing_class, phase.bytes, phase.copy_overlap
            )
            phases.append(
                CTaskResourcePhase(
                    phase.duration_ns,
                    resource,
                    0 if phase_category == NO_INDEX else phase_category + 1,
                )
            )
        offsets.append(len(phases))
    # Structural measurements repeat thousands of times. Keep one short C
    # rate row per distinct measurement; candidate validation need not scan a dense
    # task-by-transfer matrix for every schedule the planner evaluates.
    measurement_indices: dict[str, int] = {}
    task_measurements = []
    task_rates: list[float] = []
    transfer_rates: list[float] = []
    for measurement in measurements:
        index = measurement_indices.get(measurement.measurement_id)
        if index is None:
            index = len(measurement_indices)
            measurement_indices[measurement.measurement_id] = index
            row = tuple(
                interpolate_cost(measurement.overlap_costs, timing_class, size)
                for timing_class, size, _ in categories
            )
            task_rates.extend(item[0] for item in row)
            transfer_rates.extend(item[1] for item in row)
        task_measurements.append(index)

    def doubles(values: list[float]) -> object:
        return arena.keep((ctypes.c_double * len(values))(*values)) if values else None

    copy_rates = None
    if any(rates is not None for _, _, rates in categories):
        neutral = CopyOverlapRates()
        rows = [
            CCopyOverlap(**(rates or neutral).to_dict()) for _, _, rates in categories
        ]
        copy_rates = arena.keep((CCopyOverlap * len(rows))(*rows))

    return {
        "copy_overlap_rates": copy_rates,
        "task_phase_count": len(phases),
        "task_phase_offsets": arena.u32(tuple(offsets)) if phases else None,
        "task_phases": arena.keep((CTaskResourcePhase * len(phases))(*phases))
        if phases
        else None,
        "overlap_category_count": len(categories),
        "overlap_measurement_count": len(measurement_indices) if categories else 0,
        "task_overlap_measurements": arena.u32(tuple(task_measurements))
        if categories
        else None,
        "transfer_overlap_categories": arena.u32(tuple(phase_categories))
        if categories
        else None,
        "task_overlap_rates": doubles(task_rates),
        "transfer_overlap_rates": doubles(transfer_rates),
    }
