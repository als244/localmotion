"""Measured interference must not incorporate rank-arrival or post-task stalls."""

from dataclasses import replace

import pytest

from localmotion.ir import TaskOverlapCost
from localmotion.measurement.overlap_statistics import (
    PairObservation,
    paired_progress,
    price_standalone_overlap,
    probe_trials,
    probe_work_counts,
)


def test_only_reprice_matching_supported_standalone_probes():
    raw = TaskOverlapCost("reduce", 32, 0.8, 0.5)
    other = replace(raw, timing_class="fetch")
    peer = {
        "rates": [0.8, 0.5],
        "trials": {
            "transfer": [{"transfer_median_ns": 100}],
            "both": [{"interior_median_ns": 200}],
        },
    }
    observations = [
        {"timing_class": name, "bytes": 32, "per_rank": [peer, {"rates": None}]}
        for name in ("reduce", "fetch")
    ]
    evidence = {"observations": observations}
    times = {("reduce", 32): 400, ("fetch", 64): 400}
    priced = price_standalone_overlap((raw, other), evidence, times)
    assert priced == (replace(raw, transfer_rate=0.8), other)
    # A manual override or incomplete historical evidence keeps its own rate.
    edited = replace(raw, transfer_rate=0.9)
    assert price_standalone_overlap((edited,), evidence, times) == (edited,)
    peer["trials"]["both"] = [{"interior_median_ns": 99}]
    assert price_standalone_overlap((raw,), evidence, times)[0].transfer_rate == 1
    del peer["trials"]
    assert price_standalone_overlap((raw,), evidence, times) == (raw,)


def trial():
    return (
        PairObservation(0, 100, ()),
        PairObservation(0, 0, ((0, 20), (20, 40), (40, 60))),
        PairObservation(0, 140, ((20, 100), (100, 140), (140, 210))),
    )


def test_measured_rates_use_actual_overlap_and_interior_transfers():
    task, copies, pair = trial()
    assert paired_progress([task] * 5, [copies] * 5, [pair] * 5) == pytest.approx(
        (2 / 3, 0.5)
    )
    delayed = replace(pair, transfers=(*pair.transfers[:-1], (140, 1e9)))
    assert paired_progress([task] * 5, [copies] * 5, [delayed] * 5) == pytest.approx(
        (2 / 3, 0.5)
    )


def test_missing_interior_and_nonphysical_observations_are_not_guessed():
    task, copies, pair = trial()
    partial = replace(pair, transfers=((20, 100), (100, 210), (210, 300)))
    invalid = replace(pair, task_end_ns=1000)
    for value in (partial, invalid):
        assert paired_progress([task] * 5, [copies] * 5, [value] * 5) is None
    assert paired_progress(
        [task] * 5, [copies] * 5, [invalid, pair, pair, pair, pair]
    ) == pytest.approx((2 / 3, 0.5))
    assert paired_progress([task] * 2, [copies] * 2, [pair] * 2) is None


def test_work_counts_bound_tiny_tasks_and_very_large_messages():
    for runtime, transfer in ((1, 1), (10**9, 1), (1, 10**9), (2_000_000, 1_000_000)):
        tasks, copies = probe_work_counts(runtime, transfer)
        assert 1 <= tasks <= 16 and 3 <= copies <= 48
        assert tasks <= 8 or tasks * runtime <= 100_000_000
    assert probe_work_counts(3_000_000, 11_000_000)[0] == 15
    assert probe_work_counts(100_000_000, 500_000_000)[0] == 8


def test_expensive_conditioned_pair_is_supported_without_claiming_repeatability():
    task, copies, pair = trial()
    assert paired_progress([task], [copies], [pair], minimum_trials=1) == pytest.approx(
        (2 / 3, 0.5)
    )
    invalid = replace(pair, task_end_ns=1000)
    assert paired_progress([task], [copies], [invalid], minimum_trials=1) is None
    assert probe_trials(1_000_000, 100_000, 1, 20) == 3
    assert probe_trials(40_000_000, 2_000_000, 1, 40) == 1
    assert probe_trials(4_000_000_000, 2_000_000, 1, 128) == 1
    with pytest.raises(ValueError, match="positive integer"):
        paired_progress([task], [copies], [pair], minimum_trials=0)


def test_expired_start_invalidates_the_pair_even_with_good_repetitions():
    task, copies, pair = trial()
    for mode in range(3):
        series = [[task] * 3, [copies] * 3, [pair] * 3]
        series[mode][0] = replace(series[mode][0], gate_expired=True)
        assert paired_progress(*series, minimum_trials=2) is None


def test_small_apparent_speedups_are_capped_and_large_ones_rejected():
    task, copies, pair = trial()
    pair = replace(pair, task_end_ns=99, transfers=((0, 19), (19, 38.5), (38.5, 58)))
    assert paired_progress([task], [copies], [pair], minimum_trials=1) == (1.0, 1.0)
    pair = replace(pair, task_end_ns=79)
    assert paired_progress([task], [copies], [pair], minimum_trials=1) is None
