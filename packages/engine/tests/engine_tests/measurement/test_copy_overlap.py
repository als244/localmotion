"""Synthetic CUDA event windows, without a GPU or a fitted workload trace."""

from dataclasses import replace
from types import SimpleNamespace

from localmotion.communication import CommunicationInfo, copy_overlap
from localmotion.communication.collectives import CollectiveCost
from localmotion.communication.copy_overlap import Trial, progress
from localmotion.communication.requests import CollectiveRequest
from localmotion.ir import CopyOverlapRates
from localmotion.planning.transfers import _combined_overlap

HOST = CommunicationInfo(100, 80, 50, 40)


def test_pair_accounts_for_prefix_and_tail_without_assuming_equal_starts():
    # One second of isolated fetch, four shared, then one isolated collective.
    paired = Trial((1, 6), {"fetch": (0, 5)}, {"fetch": 300})
    assert progress(paired, 4, HOST, {}) == {"fetch": 0.5, "during_fetch": 0.75}
    short = replace(paired, collective=(4.99, 8.99))
    assert progress(short, 4, HOST, {}) == {"fetch": None, "during_fetch": None}


def test_three_way_interval_uses_two_way_base_and_known_single_copy_rates():
    # [0,1) fetch alone, [1,2) plus communication, [2,6) all three,
    # [6,7) both copies, [7,8) evict alone.
    paired = Trial(
        (1, 6), {"fetch": (0, 7), "evict": (2, 8)}, {"fetch": 300, "evict": 240}
    )
    rates = CopyOverlapRates(fetch=0.5, during_fetch=0.75)
    assert progress(paired, 2.75, HOST, rates.to_dict()) == {
        "concurrent_fetch": 0.5,
        "concurrent_evict": 0.75,
        "during_both": 0.5,
    }


def test_compound_replica_reduction_preserves_time_and_bytes():
    rates = CopyOverlapRates(fetch=0.25, during_fetch=0.5)
    scatter = CollectiveCost(1, 10, "measurement", copy_overlap=rates)
    replica = CollectiveCost(1, 10, "measurement")
    assert _combined_overlap([scatter, replica]) == CopyOverlapRates(
        fetch=0.5, during_fetch=2 / 3
    )
    assert _combined_overlap([replica, replica]) is None


def test_probes_one_bulk_size_per_partition_and_keeps_observations_local(monkeypatch):
    groups = ((0, 2), (1, 3))
    requests = tuple(
        CollectiveRequest("all_gather", ranks, size, "torch.float32", True)
        for size in (1024, 32 << 20, 64 << 20)
        for ranks in groups
    )
    measurements = tuple(
        {
            "per_rank": [
                {"logical_rank": r, "duration_seconds": 0.01} for r in req.ranks
            ],
        }
        for req in requests
    )
    probes = []

    def paired(batch, *args):
        probes.append(batch)
        return [
            {
                "logical_rank": r,
                "rates": CopyOverlapRates(fetch=0.5 if r % 2 else 0.75).to_dict(),
            }
            for r in range(4)
        ]

    monkeypatch.setattr(copy_overlap, "_paired", paired)
    bindings = SimpleNamespace(topology={"a": (0, 1), "b": (2, 3)})
    copy_overlap.measure_copy_overlap(
        requests, measurements, bindings, HOST, None, 64 << 20, 3
    )
    assert probes == [requests[-2:]]
    assert all("copy_overlap" not in row for row in measurements[:2])
    assert [r["copy_overlap"]["fetch"] for r in measurements[2:]] == [
        0.75,
        0.5,
        0.75,
        0.5,
    ]
    assert all("copy_overlap_trials" in row for row in measurements[-2:])
