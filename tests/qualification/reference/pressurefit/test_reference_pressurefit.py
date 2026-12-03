from __future__ import annotations

from dataclasses import replace
from functools import partial

import pytest

from engine_tests.planning.memory_search._examples import (
    training_chain_config,
    training_chain_initial,
    training_chain_program,
)
from localmotion.ir import (
    AliasGroupSpec,
    DeviceSpec,
    LocalMotionProgram,
    MemoryActionKind,
    MemoryLocation,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskProfile,
    TaskSpec,
)
from localmotion.planning.memory_search import GenericPlanningOptions, pressurefit
from localmotion.planning.memory_search.algorithms.pressurefit import (
    PressureFit,
    PressureFitOptions,
)
from localmotion.simulator import SimulationConfig
from qualification.reference.python.pressurefit import (
    pressurefit as pressurefit_reference,
)


def test_compiled_pressurefit_matches_readable_reference() -> None:
    program = training_chain_program(3)
    config = training_chain_config(256)
    initial = training_chain_initial(3)

    indexed = pressurefit(
        program,
        initial_residency=initial,
        config=config,
        generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
    )
    reference = pressurefit_reference(
        program,
        initial_residency=initial,
        config=config,
    )

    assert indexed.schedule == reference.schedule
    assert indexed.selections == reference.selections
    assert indexed.simulation == reference.simulation


@pytest.mark.parametrize("rule", ["latest-safe", "packed-fifo", "packed-fit"])
@pytest.mark.parametrize("wait_for_reduction", [False, True])
def test_fetch_deadline_follows_consumer_dependencies(rule, wait_for_reduction):
    compute = ResourceSpec("gpu", ResourceKind.COMPUTE)
    communication = ResourceSpec("gpu", ResourceKind.COMMUNICATION)
    dependencies = ("reduce_2",) if wait_for_reduction else ()
    program = LocalMotionProgram(
        devices=(DeviceSpec("gpu"),),
        alias_groups=(AliasGroupSpec("buffer", "gpu", 8),),
        objects=(ObjectSpec("input", "buffer", 0, 8),),
        profiles=tuple(TaskProfile(str(n), n, 0, "abi") for n in (0, 20, 40, 100)),
        tasks=(
            TaskSpec("start", compute, "0"),
            TaskSpec("reduce_1", communication, "40"),
            TaskSpec("reduce_2", communication, "40"),
            TaskSpec("prior_compute", compute, "20"),
            TaskSpec(
                "backward", compute, "100", inputs=("input",), dependencies=dependencies
            ),
        ),
    )
    config = SimulationConfig.single_device(
        "gpu",
        device_capacity_bytes=16,
        spill_capacity_bytes=8,
        fetch_solo_bandwidth_bytes_per_second=10**9,
        fetch_concurrent_bandwidth_bytes_per_second=10**9,
        evict_solo_bandwidth_bytes_per_second=10**9,
        evict_concurrent_bandwidth_bytes_per_second=10**9,
    )
    expected_trigger = "prior_compute" if wait_for_reduction else "start"
    options = PressureFitOptions(fetch_rules=(rule,))
    for planner in (
        PressureFit(options),
        partial(pressurefit_reference, algorithm_options=options),
    ):
        plan = planner(
            program,
            initial_residency=(ResidencySpec("buffer", MemoryLocation.SPILL),),
            config=config,
            generic=GenericPlanningOptions(minimum_object_bytes_evict_eligible=0),
        )
        (fetch,) = (
            action
            for action in plan.schedule.actions
            if action.kind is MemoryActionKind.FETCH
        )
        assert fetch.trigger_task_id == expected_trigger
        backward = next(
            task
            for task in plan.simulation.task_intervals
            if task.task_id == "backward"
        )
        assert backward.start_ns == (80 if wait_for_reduction else 20)


def test_latency_metadata_does_not_change_search_or_reference_result() -> None:
    program = training_chain_program(3)
    config = training_chain_config(256)
    initial = training_chain_initial(3)
    metadata = replace(
        config,
        devices=tuple(
            replace(device, fetch_latency_ns=(1 << 64) - 1, evict_latency_ns=300_000)
            for device in config.devices
        ),
    )
    options = GenericPlanningOptions(minimum_object_bytes_evict_eligible=0)
    baseline = pressurefit(
        program, initial_residency=initial, config=config, generic=options, workers=1
    )
    for result in (
        pressurefit(
            program,
            initial_residency=initial,
            config=metadata,
            generic=options,
            workers=1,
        ),
        pressurefit_reference(program, initial_residency=initial, config=metadata),
    ):
        assert result.schedule == baseline.schedule
        assert result.selections == baseline.selections
        assert result.simulation == baseline.simulation
        assert result.simulation_config == metadata
