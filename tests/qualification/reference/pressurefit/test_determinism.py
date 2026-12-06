from __future__ import annotations

from dataclasses import replace

import pytest

from engine_tests.planning.memory_search._examples import (
    config,
    exact_capacity_program,
    exact_capacity_residency,
    training_chain_config,
    training_chain_initial,
    training_chain_program,
)
from localmotion.planning.memory_search import GenericPlanningOptions, pressurefit
from qualification.reference.python.pressurefit.facts import build_facts
from qualification.reference.python.pressurefit.residency import (
    ResidencyPlan,
    Span,
    _pressure_by_device,
    _required_floor_pressure,
    boundary_bytes,
    reduce_pressure,
    seed_residency,
)


@pytest.mark.parametrize("workers", [1, 2, 0])
def test_candidate_parallelism_preserves_the_complete_result(workers: int) -> None:
    initial, final = exact_capacity_residency()
    options = GenericPlanningOptions(minimum_object_bytes_evict_eligible=0)

    result = pressurefit(
        exact_capacity_program(),
        initial_residency=initial,
        final_residency=final,
        config=config(),
        generic=options,
        workers=workers,
    )

    assert (
        result.schedule.digest
        == "c6924a8cffb6fb70696a8127936c299fea049cbc5e2fbd3718133ba609e23e8f"
    )
    assert result.diagnostics.selected_makespan_ns == 4_000
    # Two residency strategies and four fetch rules.
    assert result.diagnostics.candidate_evaluation_count == 8


def test_names_do_not_affect_schedule_geometry_or_makespan() -> None:
    program = exact_capacity_program()
    renamed = replace(
        program,
        measurements=(
            replace(program.measurements[0], compatibility_digest="other_abi"),
        ),
    )
    initial, final = exact_capacity_residency()

    original = pressurefit(
        program,
        initial_residency=initial,
        final_residency=final,
        config=config(),
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        workers=1,
    )
    other = pressurefit(
        renamed,
        initial_residency=initial,
        final_residency=final,
        config=config(),
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        workers=1,
    )

    assert original.schedule == other.schedule
    assert original.simulation.makespan_ns == other.simulation.makespan_ns


@pytest.mark.parametrize("fetch_headroom", [False, True])
def test_pressure_sweep_matches_scalar_boundaries(
    fetch_headroom: bool,
) -> None:
    program = training_chain_program(10)
    initial = training_chain_initial(10)
    selected_config = training_chain_config(500)
    facts = build_facts(program, (), initial, (), selected_config)
    seed = seed_residency(facts)
    plan = reduce_pressure(facts, selected_config, seed, "tight-stall")

    swept = _pressure_by_device(
        facts,
        plan,
        fetch_headroom=fetch_headroom,
    )
    for device_id in facts.object_capacity_by_device:
        assert swept[device_id] == tuple(
            boundary_bytes(
                facts,
                plan,
                boundary,
                device_id,
                fetch_headroom=fetch_headroom,
            )
            for boundary in range(-1, facts.last_boundary + 1)
        )


def test_direct_required_floor_matches_minimal_residency_sweep() -> None:
    program = training_chain_program(10)
    initial = training_chain_initial(10)
    selected_config = training_chain_config(500)
    facts = build_facts(program, (), initial, (), selected_config)
    minimal = ResidencyPlan(
        tuple(
            tuple(Span(value, value) for value in sorted(anchors))
            for anchors in facts.anchors
        ),
        facts.anchors,
    )

    assert _required_floor_pressure(facts) == _pressure_by_device(facts, minimal)


@pytest.mark.parametrize(
    ("layers", "capacity", "digest", "makespan_ns", "candidate", "actions"),
    (
        (
            1,
            224,
            "e198962c255e22a4bcf4905b34d1b135454da69e142db8bac5c65eeb65802010",
            64_000,
            "tight-stall/packed-fit",
            15,
        ),
        (
            2,
            224,
            "fa6bb56aacefeebd3c2adb6d5d7a8669d3603a3ae64942bf0262ca83de060716",
            118_000,
            "tight-stall/packed-fit",
            26,
        ),
        (
            5,
            800,
            "b13e288cd79191022cc935c30085da986e1f80f99b33fdb584c1634d92172678",
            164_000,
            "headroom-stall/packed-fifo",
            41,
        ),
        (
            10,
            500,
            "a3e79cf7ee76abee86e9c3eef810bd1f23bc8e38062284b057f26a6708b2ff02",
            310_000,
            "headroom-stall/packed-fifo",
            104,
        ),
    ),
)
def test_training_chain_schedule_artifacts_are_frozen(
    layers: int,
    capacity: int,
    digest: str,
    makespan_ns: int,
    candidate: str,
    actions: int,
) -> None:
    result = pressurefit(
        training_chain_program(layers),
        initial_residency=training_chain_initial(layers),
        config=training_chain_config(capacity),
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        workers=1,
    )

    assert result.schedule.digest == digest
    assert result.simulation.makespan_ns == makespan_ns
    assert result.diagnostics.selected_candidate_id == candidate
    assert len(result.schedule.actions) == actions
