"""Independent paired progress estimates, without fitting a training timeline."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import median
from typing import Any

from localmotion.ir import TaskOverlapCost

TRANSFER_REFERENCE_COPIES = 8


@dataclass(frozen=True)
class PairObservation:
    task_start_ns: float
    task_end_ns: float
    transfers: tuple[tuple[float, float], ...]
    gate_expired: bool = False


def paired_progress(
    solo_tasks: Sequence[PairObservation],
    solo_transfers: Sequence[PairObservation],
    together: Sequence[PairObservation],
    *,
    minimum_trials: int = 3,
) -> tuple[float, float] | None:
    """Use actual overlap and interior transfers; reject unidentifiable trials.

    Exclude the first transfer (rank arrival) and post-task tails. Require the
    requested number of supported trials and bounded median absolute deviation.
    A single trial estimates progress, not repeatability. A missing estimate is
    not a guessed tiny rate, nor evidence of zero interference.
    """
    if type(minimum_trials) is not int or minimum_trials < 1:
        raise ValueError("minimum overlap trials must be a positive integer")
    task_rates, transfer_rates = [], []
    for task, copies, pair in zip(solo_tasks, solo_transfers, together, strict=True):
        if task.gate_expired or copies.gate_expired or pair.gate_expired:
            return None
        solo = task.task_end_ns - task.task_start_ns
        elapsed = pair.task_end_ns - pair.task_start_ns
        overlap = sum(
            max(0.0, min(end, pair.task_end_ns) - max(start, pair.task_start_ns))
            for start, end in pair.transfers
        )
        if solo <= 0 or overlap <= 0 or overlap > elapsed + 1000:
            continue
        task_rate = 1 - (elapsed - solo) / overlap
        reference = [end - start for start, end in copies.transfers[1:]]
        interior = [
            end - start
            for start, end in pair.transfers[1:]
            if start >= pair.task_start_ns and end <= pair.task_end_ns
        ]
        if not reference or not interior or min(reference + interior) <= 0:
            continue
        transfer_rate = median(reference) / median(interior)
        # An apparent small speedup is consistent with timing noise. Do not
        # turn it into a predicted speedup, or keep only negative fluctuations.
        if not 0 < task_rate <= 1.05 or not 0 < transfer_rate <= 1.05:
            continue
        task_rates.append(min(task_rate, 1.0))
        transfer_rates.append(min(transfer_rate, 1.0))
    if len(task_rates) < minimum_trials:
        return None
    for values in (task_rates, transfer_rates):
        center = median(values)
        if median(abs(value - center) for value in values) > 0.25 * center:
            return None
    return median(task_rates), median(transfer_rates)


def observed_cost(observation: Mapping[str, Any]) -> TaskOverlapCost | None:
    """Preserve the probe's conservative aggregation over supported ranks."""
    supported = [
        row["rates"]
        for row in observation.get("per_rank", ())
        if row["rates"] is not None
    ]
    if not supported:
        return None
    return TaskOverlapCost(
        observation["timing_class"],
        observation["bytes"],
        min(row[0] for row in supported),
        min(row[1] for row in supported),
    )


def _trial_median(trials: Sequence[Mapping[str, Any]], key: str) -> float | None:
    times: list[float] = [trial[key] for trial in trials if trial.get(key) is not None]
    if not times or not all(
        isinstance(t, (float, int)) and math.isfinite(t) and t > 0 for t in times
    ):
        return None
    return median(times)


def price_standalone_overlap(
    costs: tuple[TaskOverlapCost, ...],
    calibration: Mapping[str, Any],
    isolated_ns: Mapping[tuple[str, int], float],
) -> tuple[TaskOverlapCost, ...]:
    """Apply the measured extra time to each isolated collective baseline.

    A probe issues a burst. Its steady-state transfer time can be much
    shorter than a single collective, particularly for small messages.
    Applying the burst slowdown to the entire isolated latency exaggerates
    the cost of startup. Preserve the raw observation and only rebase rates
    that still match the recorded calibration.
    """
    if not costs or not isolated_ns or not isinstance(calibration, Mapping):
        return costs
    replacements = {}
    for row in calibration.get("observations", ()):
        base = isolated_ns.get((row.get("timing_class"), row.get("bytes")))
        if not base:
            continue
        observed = observed_cost(row)
        if observed is None or observed not in costs:
            continue
        delay = 0.0
        for peer in row["per_rank"]:
            if peer["rates"] is None:
                continue
            trials = peer.get("trials", {})
            solo = _trial_median(trials.get("transfer", ()), "transfer_median_ns")
            paired = _trial_median(trials.get("both", ()), "interior_median_ns")
            if solo is None or paired is None:
                # Older evidence can include rates without the trial times.
                break
            delay = max(delay, paired - solo)
        else:
            replacements[observed] = replace(
                observed, transfer_rate=base / (base + delay)
            )
    return tuple(replacements.get(cost, cost) for cost in costs)


def probe_work_counts(runtime_ns: int, transfer_ns: int) -> tuple[int, int]:
    """Bound work while obtaining several transfers fully inside a task burst."""
    # A short forward can finish before the first two large collectives.
    # Only extend the burst beyond eight calls if the projected task work
    # still fits in 100 ms. The admission bound stays one task workspace.
    task_limit = max(8, min(16, 100_000_000 // max(1, runtime_ns)))
    tasks = max(1, min(task_limit, math.ceil(4 * transfer_ns / max(1, runtime_ns))))
    copies = max(3, min(48, math.ceil(1.25 * tasks * runtime_ns / max(1, transfer_ns))))
    return tasks, copies


def probe_trials(runtime_ns: int, transfer_ns: int, tasks: int, copies: int) -> int:
    """Repeat cheap pairs; do not multiply seconds-long tasks by a fixed five.

    Three trials are cheap when their estimated isolated and concurrent work
    together fits 100 ms, including one shared eight-transfer reference burst.
    Always take at least one complete conditioned pair and its solo references.
    This estimate bounds extra repetitions, not the duration of one task.
    """
    pair_ns = 2 * tasks * runtime_ns + copies * transfer_ns
    return (
        3 if 3 * pair_ns + TRANSFER_REFERENCE_COPIES * transfer_ns <= 100_000_000 else 1
    )
