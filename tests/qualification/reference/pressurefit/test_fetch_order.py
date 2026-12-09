"""Fetch queues honor consumer deadlines and assembled input sizes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from engine_tests.planning.memory_search._examples import COMPUTE, DEVICE, config
from localmotion.ir import (
    AliasGroupSpec,
    LocalMotionProgram,
    MemoryActionKind,
    MemoryLocation,
    ObjectSpec,
    ResidencySpec,
    TaskCost,
    TaskSpec,
)
from localmotion.planning.memory_search import GenericPlanningOptions
from localmotion.planning.memory_search.algorithms.pressurefit import PressureFit
from localmotion.planning.memory_search.algorithms.pressurefit.options import (
    PressureFitOptions,
)
from localmotion.simulator import simulate
from qualification.reference.python.pressurefit import (
    pressurefit as reference_pressurefit,
)


@pytest.mark.parametrize("rule", ["latest-safe", "packed-fifo", "packed-fit"])
def test_same_trigger_fetches_follow_consumer_order_and_avoid_exposed_stall(rule):
    # Alias order opposes consumption order, as it does for gradients
    # produced in ascending microbatch order and consumed in reverse.
    program = LocalMotionProgram(
        devices=(DEVICE,),
        alias_groups=(
            AliasGroupSpec("later", "cuda_0", 61),
            AliasGroupSpec("sooner", "cuda_0", 61),
        ),
        objects=(
            ObjectSpec("later_value", "later", 0, 61),
            ObjectSpec("sooner_value", "sooner", 0, 61),
        ),
        measurements=(
            TaskCost("control", 0, 0, "task_abi"),
            TaskCost("compute", 1_000, 0, "task_abi"),
        ),
        tasks=(
            TaskSpec("setup", COMPUTE, "control"),
            TaskSpec("first", COMPUTE, "compute", inputs=("sooner_value",)),
            TaskSpec("second", COMPUTE, "compute", inputs=("later_value",)),
        ),
    )
    arguments = dict(
        initial_residency=tuple(
            ResidencySpec(a.alias_group_id, MemoryLocation.SPILL)
            for a in program.alias_groups
        ),
        config=config(),
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        workers=1,
    )
    options = PressureFitOptions(
        residency_strategies=("tight-stall",), fetch_rules=(rule,)
    )
    result = PressureFit(options)(program, **arguments)
    reference = reference_pressurefit(program, algorithm_options=options, **arguments)
    assert result.schedule == reference.schedule
    assert result.simulation == reference.simulation
    fetches = [a for a in result.schedule.actions if a.kind is MemoryActionKind.FETCH]
    assert [(a.trigger_task_id, a.alias_group_id) for a in fetches] == [
        ("setup", "sooner"),
        ("setup", "later"),
    ]
    assert result.simulation.makespan_ns == 3_000
    first = next(t for t in result.simulation.task_intervals if t.task_id == "first")
    assert first.start_ns == 1_000
    # Counterfactual changes only the same-boundary FIFO ordering. The
    # later-needed copy otherwise adds a whole transfer to the critical path.
    indices = [
        i
        for i, a in enumerate(result.schedule.actions)
        if a.kind is MemoryActionKind.FETCH
    ]
    old = list(result.schedule.actions)
    old[indices[0]], old[indices[1]] = old[indices[1]], old[indices[0]]
    delayed = simulate(
        program, replace(result.schedule, actions=tuple(old)), config=config()
    )
    assert delayed.makespan_ns == 4_000


@pytest.mark.parametrize("rule", ["latest-safe", "packed-fifo", "packed-fit"])
def test_equal_deadline_fetches_start_largest_input_first(rule):
    sizes = {"later": 160, "small": 4, "tie_z": 80, "tie_a": 80, "middle": 32}
    program = LocalMotionProgram(
        devices=(DEVICE,),
        alias_groups=tuple(AliasGroupSpec(k, "cuda_0", n) for k, n in sizes.items()),
        objects=tuple(ObjectSpec(k, k, 0, n) for k, n in sizes.items()),
        measurements=(TaskCost("cost", 0, 0, "task_abi"),),
        tasks=(
            TaskSpec("setup", COMPUTE, "cost"),
            TaskSpec(
                "consume", COMPUTE, "cost", inputs=("small", "tie_z", "middle", "tie_a")
            ),
            TaskSpec("last", COMPUTE, "cost", inputs=("later",)),
        ),
    )
    arguments = dict(
        initial_residency=tuple(ResidencySpec(k, MemoryLocation.SPILL) for k in sizes),
        config=config(capacity=sum(sizes.values())),
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        workers=1,
    )
    options = PressureFitOptions(
        residency_strategies=("tight-stall",), fetch_rules=(rule,)
    )
    result = PressureFit(options)(program, **arguments)
    reference = reference_pressurefit(program, algorithm_options=options, **arguments)
    assert result.schedule == reference.schedule
    fetches = [a for a in result.schedule.actions if a.kind is MemoryActionKind.FETCH]
    assert [(a.trigger_task_id, a.alias_group_id) for a in fetches] == [
        ("setup", "tie_z"),
        ("setup", "tie_a"),
        ("setup", "middle"),
        ("setup", "small"),
        ("consume", "later"),
    ]
