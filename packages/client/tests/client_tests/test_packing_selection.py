"""Actual packing respects partitions, original limits and scheduled padding."""

import subprocess
import sys

import numpy as np
import pytest

from localmotion_client import BatchConfig, Datum
from localmotion_client.buffers import BufferBudget
from localmotion_client.inputs.packing import PackingError, pack_batch
from localmotion_client.inputs.rebalance import rebalance_groups
from localmotion_client.inputs.selection import PackingCandidate, select_packing
from localmotion_client.inputs.shapes import BufferShape, PackingSchedule
from localmotion_client.inputs.validation import validate_batch
from localmotion_client.placement import GroupRef, InputFieldPlacement, InputPlacement
from localmotion_client.protocol.inputs import Capacity, InputSchema, TensorField
from localmotion_client.protocol.payload import snapshot_batch


def schema():
    path = ("inputs", "tokens")
    return InputSchema(
        [TensorField(path, "int64", ("length",), "pack", 0)],
        [
            Capacity("tokens", "tokens", "sum", path, 0, scheduled=True),
            Capacity("longest", "tokens", "max", path, 0),
            Capacity("records", "records", "count"),
        ],
    )


@pytest.mark.parametrize(
    "length,count,fit", [(4088, 512, True), (4088, 513, False), (2040, 1024, True)]
)
@pytest.mark.parametrize("cooperators", [1, 2])
def test_two_million_token_example_uses_actual_eight_partition_packing(
    length, count, fit, cooperators
):
    contract = schema()
    limits = BatchConfig(limits={"tokens": 2097152, "longest": 4096, "records": 8192})
    placement = InputPlacement(
        GroupRef(
            "inputs",
            tuple(
                tuple(range(i * cooperators, (i + 1) * cooperators)) for i in range(8)
            ),
        ),
        fields=[InputFieldPlacement(("inputs", "tokens"))],
    )
    physical = BufferShape(1024, {("inputs", "tokens"): (262144,)})
    schedule = PackingSchedule("eight", [(physical,)] * 8)
    candidates = [PackingCandidate("prepared", 0, schedule)]
    records = [
        Datum({"tokens": np.zeros(length, dtype=np.int64)}) for _ in range(count)
    ]
    budget = BufferBudget(128 << 20)
    with snapshot_batch(records, budget) as snapshot:
        batch = validate_batch(snapshot, contract, limits)
        assert batch.capacities["tokens"] <= 2097152
        if not fit:
            with pytest.raises(PackingError, match="no packing found"):
                select_packing(batch, [limits], placement, candidates, proofs={})
        else:
            candidate, assignment = select_packing(
                batch, [limits], placement, candidates, proofs={}
            )
            assert candidate.id == "prepared"
            assert sorted(i for row in assignment.records for i in row) == list(
                range(count)
            )
            assert all(len(row) * length <= 262144 for row in assignment.records)
            assert assignment.schedule.capacities(contract) == {"tokens": 2097152}
    assert budget.used == (0, 0)


def test_scheduled_padding_cannot_create_a_third_64k_microbatch_in_128k():
    contract = schema()
    limits = BatchConfig(limits={"tokens": 131072, "longest": 65536, "records": 1024})
    placement = InputPlacement.independent(
        1, fields=[InputFieldPlacement(("inputs", "tokens"))]
    )
    buffer = BufferShape(1024, {("inputs", "tokens"): (65536,)})
    schedule = PackingSchedule("too-many", [(buffer,) * 3])
    with snapshot_batch([Datum({"tokens": [1]})], BufferBudget(1 << 20)) as snapshot:
        batch = validate_batch(snapshot, contract, limits)
        with pytest.raises(ValueError, match="including padding"):
            select_packing(
                batch,
                [limits],
                placement,
                [PackingCandidate("bad", 0, schedule)],
                proofs={},
            )


@pytest.mark.parametrize("partitions,cooperators", [(1, 1), (2, 2)])
@pytest.mark.parametrize("buffer_count,repair_budget", [(2, 0), (8, 10000)])
def test_variable_conversations_balance_record_slots_without_extra_buffers(
    partitions, cooperators, buffer_count, repair_budget
):
    # Actual first UltraChat batch. Two 32K buffers fit with balanced greedy.
    # Eight 8K buffers leave only 203 spare positions across all 58 conversations.
    lengths = [
        1013,
        1046,
        915,
        913,
        770,
        1797,
        1102,
        1957,
        609,
        1674,
        1854,
        1947,
        3507,
        1450,
        870,
        1392,
        915,
        1702,
        871,
        589,
        442,
        682,
        1095,
        1834,
        1131,
        1353,
        492,
        704,
        899,
        1622,
        2432,
        672,
        1863,
        966,
        1262,
        932,
        1224,
        1108,
        345,
        627,
        1194,
        1351,
        509,
        1373,
        950,
        883,
        1050,
        1385,
        513,
        960,
        1013,
        616,
        485,
        2060,
        417,
        1102,
        497,
        397,
    ]
    contract = schema()
    limits = BatchConfig(limits={"tokens": 65536, "longest": 8192, "records": 64})
    placement = InputPlacement(
        GroupRef(
            "inputs",
            tuple(
                tuple(range(i * cooperators, (i + 1) * cooperators))
                for i in range(partitions)
            ),
        ),
        fields=[InputFieldPlacement(("inputs", "tokens"))],
    )
    slots, capacity = 64 // buffer_count, 65536 // buffer_count
    physical = BufferShape(slots, {("inputs", "tokens"): (capacity,)})
    schedule = PackingSchedule(
        "ultrachat", [(physical,) * (buffer_count // partitions)] * partitions
    )
    records = [Datum({"tokens": np.arange(n)}) for n in lengths]
    with snapshot_batch(records, BufferBudget(4 << 20)) as snapshot:
        batch = validate_batch(snapshot, contract, limits)
        assignment = pack_batch(
            batch, contract, limits, placement, schedule, max_repair_nodes=repair_budget
        )
        if buffer_count == 2:
            assert assignment.strategy == "balanced" and assignment.repair_nodes == 0
        else:
            assert assignment.strategy == "repair"
            assert 0 < assignment.repair_nodes < repair_budget
        assert len(assignment.records) == buffer_count
        assert sorted(i for row in assignment.records for i in row) == list(range(58))
        assert all(len(row) <= slots for row in assignment.records)
        assert all(
            sum(lengths[i] for i in row) <= capacity for row in assignment.records
        )
        assert sum(lengths) == 65333
        assert assignment.schedule.capacities(contract) == {"tokens": 65536}


def test_exchanges_preserve_group_sizes_multiple_extents_and_shared_values():
    # Each group consumes (records, first packed extent, second packed extent).
    costs = [
        (1, 5, 2),
        (1, 3, 5),
        (1, 2, 2),
        (1, 4, 1),
        (2, 7, 3),
        (2, 1, 1),
        (1, 1, 6),
        (1, 5, 1),
        (1, 2, 5),
        (1, 7, 6),
    ]
    capacities = [(4, 12, 10), (4, 11, 12), (4, 10, 11), (5, 11, 11)]
    shared = [1, 1, 1, 0, 0, 1, 0, 0, 1, 1]

    def accepts(group, buffer, resident):
        return (group != 7 or buffer in (1, 3)) and (
            resident is None or shared[group] == shared[resident]
        )

    assignment, checks = rebalance_groups(
        [9, 4, 6, 1, 0, 8, 7, 5, 3, 2], costs, capacities, accepts, 1000
    )
    assert assignment is not None and 0 < checks <= 1000
    assert sorted(group for row in assignment for group in row) == list(range(10))
    for index, (row, limits) in enumerate(zip(assignment, capacities, strict=True)):
        assert all(accepts(group, index, row[0]) for group in row)
        assert all(
            sum(costs[group][axis] for group in row) <= cap
            for axis, cap in enumerate(limits)
        )


def test_client_validation_imports_without_engine_or_gpu_frameworks():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('torch','triton','mlops','localmotion','localmotion_workloads'):
    sys.modules[name] = None
from localmotion_client import TrainingClient
from localmotion_client.batch_validation import BatchValidator
from localmotion_client.inputs.selection import select_packing
assert callable(TrainingClient.validate_batch)
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
