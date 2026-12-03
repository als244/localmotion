from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from localmotion.planning.memory_search.admission.placement import (
    place_lifetimes as place,
)
from localmotion.planning.memory_search.admission.placement import (
    place_record_array,
)
from localmotion.planning.memory_search.capi import CLeaseIdentity, CLeaseLifetime
from qualification.reference.python.admission import place_lifetimes as place_reference


@dataclass(frozen=True, slots=True)
class _Lease:
    """The four numbers placement reads, and nothing else."""

    bytes: int
    alignment: int
    predicted_start_ns: int
    predicted_end_ns: int


def _lifetimes(seed: int, count: int) -> list[_Lease]:
    """Random leases with the shapes a real schedule produces."""

    rng = random.Random(seed)
    items = []
    for _ in range(count):
        start = rng.randrange(0, 10_000)
        items.append(
            _Lease(
                bytes=rng.choice((1, 4, 512, 4096, 1 << 20)) * rng.randrange(1, 64),
                alignment=rng.choice((1, 256, 512, 4096)),
                predicted_start_ns=start,
                predicted_end_ns=start + rng.randrange(0, 3_000),
            )
        )
    return items


def _distinct_sizes(seed: int, count: int) -> list[_Lease]:
    """Leases no two of which can tie, so the order is fully determined."""

    rng = random.Random(seed)
    return [
        _Lease(
            bytes=(index + 1) * 4096,
            alignment=rng.choice((1, 256, 512)),
            predicted_start_ns=(start := rng.randrange(0, 10_000)),
            predicted_end_ns=start + rng.randrange(0, 3_000),
        )
        for index in range(count)
    ]


def test_empty_placement_requires_nothing() -> None:
    assert place([]) == ((), 0)


def test_disjoint_lifetimes_share_one_offset() -> None:
    items = [
        _Lease(1024, 512, 0, 10),
        _Lease(1024, 512, 10, 20),
        _Lease(1024, 512, 20, 30),
    ]
    offsets, required = place(items)

    assert offsets == (0, 0, 0)
    assert required == 1024


def test_executable_placement_respects_dispatch_and_device_intervals() -> None:
    # GPU time permits A/B reuse; dispatch still owns A when it reserves B.
    # B/C overlap on the GPU alone. D can reuse an address on both axes.
    gpu = [(0, 10), (10, 20), (15, 25), (25, 35)]
    dispatch = [(1, 5), (3, 6), (6, 8), (8, 10)]
    records = (CLeaseLifetime * 4)(*(CLeaseLifetime(512, 256, a, b) for a, b in gpu))
    ids = (CLeaseIdentity * 4)(
        *(CLeaseIdentity(i, a, b) for i, (a, b) in enumerate(dispatch))
    )
    offsets, required = place_record_array(records, 4, identities=ids)
    a, b, c, d = offsets.tolist()
    assert a != b and b != c and d == 0
    assert required == 1024


def test_two_interval_placement_matches_reference_with_resident_leases() -> None:
    for seed in range(8):
        rows = _lifetimes(seed, 90)
        randomizer = random.Random(seed)
        causal = [(i, i + randomizer.randint(1, 15)) for i in range(len(rows))]
        mask = np.array([i % 7 == 0 for i in range(len(rows))])
        records = (CLeaseLifetime * len(rows))(
            *(
                CLeaseLifetime(
                    row.bytes,
                    row.alignment,
                    row.predicted_start_ns,
                    row.predicted_end_ns,
                )
                for row in rows
            )
        )
        ids = (CLeaseIdentity * len(rows))(
            *(CLeaseIdentity(i, start, end) for i, (start, end) in enumerate(causal))
        )
        actual, size = place_record_array(records, len(rows), mask, identities=ids)
        expected, reference_size = place_reference(
            rows, mask.tolist(), causal_intervals=causal
        )
        assert tuple(actual.tolist()) == expected
        assert size == reference_size


def test_overlapping_lifetimes_stack() -> None:
    items = [
        _Lease(1024, 512, 0, 30),
        _Lease(1024, 512, 10, 20),
    ]
    offsets, required = place(items)

    assert offsets == (0, 1024)
    assert required == 2048


def test_alignment_is_honoured() -> None:
    items = [
        _Lease(100, 1, 0, 30),
        _Lease(100, 512, 0, 30),
    ]
    offsets, required = place(items)

    assert offsets[1] % 512 == 0
    assert offsets[1] >= 100
    assert required == offsets[1] + 100


def test_result_is_independent_of_input_order() -> None:
    """Placement has no identity column, so the input index breaks ties; where
    nothing ties, the layout is a function of the records alone."""

    items = _distinct_sizes(seed=7, count=200)
    shuffled = list(items)
    random.Random(11).shuffle(shuffled)

    _, required = place(items)
    _, shuffled_required = place(shuffled)

    assert required == shuffled_required


def test_compiled_placement_matches_readable_reference() -> None:
    for seed in range(12):
        items = _lifetimes(seed=seed, count=150)

        compiled_offsets, compiled_required = place(items)
        reference_offsets, reference_required = place_reference(items)

        assert compiled_offsets == reference_offsets, f"offsets differ at {seed=}"
        assert compiled_required == reference_required, f"size differs at {seed=}"


def test_placed_leases_never_overlap_in_both_time_and_address() -> None:
    items = _lifetimes(seed=3, count=250)
    offsets, required = place(items)

    for left, item in enumerate(items):
        for right in range(left + 1, len(items)):
            other = items[right]
            overlaps_in_time = (
                item.predicted_start_ns < other.predicted_end_ns
                and other.predicted_start_ns < item.predicted_end_ns
            )
            overlaps_in_address = (
                offsets[left] < offsets[right] + other.bytes
                and offsets[right] < offsets[left] + item.bytes
            )
            assert not (overlaps_in_time and overlaps_in_address)
        assert offsets[left] + item.bytes <= required


def test_excluded_leases_are_left_out_of_the_layout() -> None:
    items = _lifetimes(seed=5, count=120)
    excluded = [index % 3 == 0 for index in range(len(items))]

    compiled_offsets, compiled_required = place(items, excluded)
    reference_offsets, reference_required = place_reference(items, excluded)
    kept_offsets, kept_required = place(
        [item for item, skip in zip(items, excluded, strict=True) if not skip]
    )

    assert compiled_offsets == reference_offsets
    assert compiled_required == reference_required == kept_required
    assert all(
        compiled_offsets[index] == 0 for index, skip in enumerate(excluded) if skip
    )
    assert (
        tuple(
            offset
            for offset, skip in zip(compiled_offsets, excluded, strict=True)
            if not skip
        )
        == kept_offsets
    )
