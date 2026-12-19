"""A network scenario can change timing but never the measured geometry or memory."""

from dataclasses import replace

import pytest

from localmotion import CommunicationInfo, apply_measurements
from localmotion.communication.collectives import collective_cost
from localmotion.communication.overlap import overlap_routes
from localmotion.ir import CopyOverlapRates, TaskOverlapCost
from localmotion.simulator.indexing.timing import interpolate_cost
from localmotion.training.preparation.artifacts.cost_evidence import (
    communication_edits,
    transfer_scenario,
)
from localmotion_client import OverlapRates, TransferRates

from ._example import measurements, program


def _fixture():
    topology = {"left": (0,), "right": (1,)}
    groups = ((0, 1),)
    rows = tuple(
        dict(
            operation="all_gather",
            ranks=groups[0],
            dtype="torch.float32",
            tensor_bytes=size,
            inplace=True,
            topology=topology,
            setup={"gpu": "test"},
            memory={"workspace_bytes": 4096, "memory_kind": "static"},
            duration_seconds=size / 1e9,
        )
        for size in (64, 128, 256)
    )
    info = CommunicationInfo(
        1e9, 1e9, topology=topology, fixed_device_bytes=1024, measurements=rows
    )
    shards = {
        f"shard-{r['tensor_bytes']}": dict(
            padded_bytes=r["tensor_bytes"],
            shard_bytes=r["tensor_bytes"] // 2,
            dtype=r["dtype"],
            groups=groups,
        )
        for r in rows
    }
    source = replace(
        program(), setup=rows[0]["setup"], bindings={"weight_shards": shards}
    )
    route = overlap_routes(source, info)[0].timing_class
    values = measurements()
    values.setup = dict(source.setup)
    values.tasks["update_impl"] = replace(
        values.tasks["update_impl"],
        overlap_costs=(
            TaskOverlapCost(route, 32, 0.5, 0.6),
            TaskOverlapCost(route, 128, 0.9, 0.8),
        ),
    )
    return apply_measurements(source, values), info, route


def _cost(info, size):
    return collective_cost(
        info,
        operation="all_gather",
        ranks=(0, 1),
        dtype="torch.float32",
        tensor_bytes=size,
        inplace=True,
        setup={"gpu": "test"},
    )


def test_overlap_override_preserves_outside_sizes_and_interpolated_partner(tmp_path):
    source, info, route = _fixture()
    original = info.to_dict()
    scenario = TransferRates(
        "shared link",
        overlap=[
            OverlapRates(
                scope="inter_node",
                min_bytes=128,
                max_bytes=128,
                operation="all_gather",
                group_size=2,
                compute=0.4,
                fetch=0.6,
                collective_during_both=0.45,
            ),
            OverlapRates(min_bytes=128, max_bytes=128, fetch=0.55),
            OverlapRates(scope="intra_node", collective_during_compute=0.1, fetch=0.2),
            OverlapRates(group_size=4, compute=0.14),
            OverlapRates(operation="all_reduce", compute=0.2),
        ],
    )
    changed = transfer_scenario(info, scenario)
    changed.save(tmp_path / "communication.lm")
    restored = CommunicationInfo.load(tmp_path / "communication.lm")
    assert changed == restored and info.to_dict() == original
    assert changed.measurements == info.measurements
    assert _cost(restored, 128).copy_overlap == CopyOverlapRates(
        fetch=0.55, during_both=0.45
    )
    assert _cost(restored, 64).copy_overlap is None
    assert _cost(restored, 256).copy_overlap is None
    before = source.task_measurements["update_impl"].overlap_costs
    tasks = {t.measurement_id: t for t in source._costed_ir(restored).measurements}
    costs = tasks["update_impl"].overlap_costs
    for size in (32, 64, 128):
        x, y = interpolate_cost(before, route, size)
        assert interpolate_cost(costs, route, size) == pytest.approx(
            (0.4 if size == 64 else x, y)
        )
    assert interpolate_cost(tasks["boundary"].overlap_costs, route, 64) == (0.4, 1)
    assert interpolate_cost(tasks["boundary"].overlap_costs, route, 128) == (1, 1)
    with pytest.raises(ValueError, match="physical evidence"):
        communication_edits(info, replace(changed, fixed_device_bytes=1))


def test_missing_preserves_exact_neutral_profiles_and_estimates_unobserved_routes():
    source, info, route = _fixture()
    neutral = CopyOverlapRates()
    first, *rest = info.measurements
    info = replace(
        info, measurements=({**first, "copy_overlap": neutral.to_dict()}, *rest)
    )
    scenario = TransferRates(
        "fallback",
        mode="missing",
        fetch_gib_per_second=2,
        fetch_concurrent_gib_per_second=0.4,
        scale_out_gib_per_second=16,
        scale_out_latency_seconds=2e-6,
        overlap=OverlapRates(
            compute=0.75,
            collective_during_compute=0.9,
            concurrent_evict=0.45,
            collective_during_evict=0.38,
        ),
    )
    changed = transfer_scenario(info, scenario)
    assert changed.fetch_bytes_per_second == info.fetch_bytes_per_second
    assert changed.fetch_concurrent_bytes_per_second == 0.4 * (1 << 30)
    assert _cost(changed, 64) == _cost(info, 64)
    assert _cost(changed, 128).duration_seconds == _cost(info, 128).duration_seconds
    assert _cost(changed, 128).copy_overlap == CopyOverlapRates(
        concurrent_evict=0.45, during_evict=0.38
    )
    assert _cost(changed, 512).source == "ring"
    assert _cost(changed, 512).copy_overlap == _cost(changed, 128).copy_overlap
    assert changed.measurements == info.measurements
    tasks = {t.measurement_id: t for t in source._costed_ir(changed).measurements}
    assert (
        tasks["update_impl"].overlap_costs
        == source.task_measurements["update_impl"].overlap_costs
    )
    assert interpolate_cost(tasks["boundary"].overlap_costs, route, 64) == (0.75, 0.9)


def test_repricing_duration_preserves_original_and_cannot_forge_it():
    _, info, _ = _fixture()
    changed = transfer_scenario(
        info,
        TransferRates(
            "slower", scale_out_gib_per_second=0.1, scale_out_latency_seconds=1e-6
        ),
    )
    assert _cost(changed, 128).source == "estimate"
    assert _cost(changed, 128).duration_seconds == pytest.approx(
        1e-6 + 64 / (0.1 * 2**30)
    )
    assert (
        changed.measurements[0]["measured_duration_seconds"]
        == _cost(info, 64).duration_seconds
    )
    first, *rest = changed.measurements
    with pytest.raises(ValueError, match="preserve the measured duration"):
        communication_edits(
            info,
            replace(
                changed,
                measurements=({**first, "measured_duration_seconds": 0.1}, *rest),
            ),
        )
