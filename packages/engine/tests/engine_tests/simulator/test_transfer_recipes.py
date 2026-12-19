"""Backing capacity, phase dependencies, and host/collective resource accounting."""

from __future__ import annotations

import ctypes
from dataclasses import replace

import pytest

from localmotion.ir import (
    AliasGroupSpec,
    CopyOverlapRates,
    DeviceSpec,
    LocalMotionProgram,
    MemoryAction,
    MemoryActionKind,
    MemoryLocation,
    MemorySchedule,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskCost,
    TaskResourcePhase,
    TaskSpec,
    TransferPhase,
    TransferSpec,
    ValidationError,
)
from localmotion.simulator import SimulationConfig, simulate
from localmotion.simulator.capi import CProgram, simulator_api
from localmotion.simulator.indexing.template import index_simulation_template
from localmotion.simulator.model import (
    DeviceSimulationConfig,
    SimulationInfeasibleError,
)

G = 1_000_000_000


def recipe(size=100, gather=60, scatter=80, resource="group"):
    return TransferSpec(
        size,
        (
            TransferPhase("copy", size),
            TransferPhase("timed", duration_ns=gather, resource=resource),
        ),
        (
            TransferPhase("timed", duration_ns=scatter, resource=resource),
            TransferPhase("copy", size),
        ),
    )


def case(*, fetching=True, evicting=False, fetch_recipe=None, evict_recipe=None):
    aliases = []
    initial = []
    actions = []
    final = []
    for name, enabled, direction, spec in (
        ("weight", fetching, MemoryActionKind.FETCH, fetch_recipe or recipe()),
        ("gradient", evicting, MemoryActionKind.EVICT, evict_recipe or recipe()),
    ):
        if not enabled:
            continue
        aliases.append(AliasGroupSpec(name, "gpu", 400, transfer=spec))
        fetch = direction == MemoryActionKind.FETCH
        initial.append(
            ResidencySpec(
                name, MemoryLocation.SPILL if fetch else MemoryLocation.DEVICE
            )
        )
        final.append(
            ResidencySpec(
                name, MemoryLocation.DEVICE if fetch else MemoryLocation.SPILL
            )
        )
        actions.append(MemoryAction("entry", name, direction))
    program = LocalMotionProgram(
        (DeviceSpec("gpu"),),
        tuple(aliases),
        tuple(ObjectSpec(a.alias_group_id, a.alias_group_id, 0, 400) for a in aliases),
        (TaskCost("empty", 0, 0, "v1"), TaskCost("use", 10, 0, "v1")),
        (
            TaskSpec("entry", ResourceSpec("gpu", ResourceKind.CONTROL), "empty"),
            TaskSpec(
                "consumer",
                ResourceSpec("gpu", ResourceKind.COMPUTE),
                "use",
                dependencies=("entry",),
                inputs=("weight",) if fetching else (),
            ),
        ),
    )
    schedule = MemorySchedule(tuple(initial), tuple(actions), tuple(final))
    config = SimulationConfig(
        (DeviceSimulationConfig("gpu", 800, G, G // 2, G, G // 2),), 200
    )
    return program, schedule, config


def test_fetch_waits_for_gather_and_charges_full_gpu_but_owned_cpu_storage():
    program, schedule, config = case()
    result = simulate(program, schedule, config=config)
    assert result.makespan_ns == 170
    assert result.spill_peak_bytes == 100
    assert result.device_peaks[0].object_bytes == 400
    assert result.transfer_intervals[0].bytes == 100
    assert result.task_intervals[-1].start_ns == 160
    with pytest.raises(SimulationInfeasibleError):
        simulate(program, schedule, config=replace(config, spill_capacity_bytes=99))
    with pytest.raises(SimulationInfeasibleError):
        simulate(
            program,
            schedule,
            config=replace(
                config, devices=(replace(config.devices[0], capacity_bytes=399),)
            ),
        )


def test_reduce_scatter_precedes_shard_offload():
    program, schedule, config = case(fetching=False, evicting=True)
    result = simulate(program, schedule, config=config)
    assert result.makespan_ns == 180
    assert result.spill_peak_bytes == 100
    assert result.transfer_intervals[0].bytes == 100


def test_collectives_do_not_occupy_host_copy_bandwidth():
    program, schedule, config = case(
        evicting=True, fetch_recipe=recipe(gather=100), evict_recipe=recipe(scatter=100)
    )
    result = simulate(program, schedule, config=config)
    assert {t.alias_group_id: t.end_ns for t in result.transfer_intervals} == {
        "weight": 200,
        "gradient": 200,
    }
    assert result.makespan_ns == 210


def test_collective_resource_waits_are_included_in_readiness():
    program, schedule, config = case(
        evicting=True,
        fetch_recipe=recipe(size=20, gather=200),
        evict_recipe=recipe(scatter=1000),
    )
    result = simulate(program, schedule, config=config)
    transfers = {t.alias_group_id: t for t in result.transfer_intervals}
    assert transfers["weight"].end_ns == 1200
    assert transfers["gradient"].end_ns == 1100
    assert "transfer-resource" in transfers["weight"].stall_reasons
    assert result.task_intervals[-1].start_ns == 1200
    # Waiting from 20 to 1000 is part of the fetch, outside its collective.
    assert sorted(result.transfer_phases) == [
        (0, 0, 0, 20),
        (0, 1, 1000, 1200),
        (1, 0, 0, 1000),
        (1, 1, 1000, 1100),
    ]


def test_ordered_collective_does_not_overtake_a_reduction_behind_a_copy():
    def ordered(spec):
        return replace(
            spec,
            fetch=tuple(
                replace(phase, submission_ordered=phase.kind == "timed")
                for phase in spec.fetch
            ),
            evict=tuple(
                replace(phase, submission_ordered=phase.kind == "timed")
                for phase in spec.evict
            ),
        )

    program, schedule, config = case(
        evicting=True,
        fetch_recipe=ordered(recipe(size=20, gather=200)),
        evict_recipe=ordered(recipe(scatter=1000)),
    )
    program = replace(
        program,
        alias_groups=(*program.alias_groups, AliasGroupSpec("ordinary", "gpu", 1000)),
        objects=(*program.objects, ObjectSpec("ordinary", "ordinary", 0, 1000)),
    )
    schedule = replace(
        schedule,
        initial_residency=(
            *schedule.initial_residency,
            ResidencySpec("ordinary", MemoryLocation.DEVICE),
        ),
        actions=(
            MemoryAction("entry", "ordinary", MemoryActionKind.EVICT),
            *schedule.actions,
        ),
        final_residency=(
            *schedule.final_residency,
            ResidencySpec("ordinary", MemoryLocation.SPILL),
        ),
    )
    config = replace(
        config,
        spill_capacity_bytes=2000,
        devices=(replace(config.devices[0], capacity_bytes=2000),),
    )
    result = simulate(program, schedule, config=config)
    transfers = {item.alias_group_id: item for item in result.transfer_intervals}
    # The initial 20-byte fetch shares bandwidth for 40 ns. The ordinary
    # eviction ends at 1020, then reduction [1020,2020] precedes the gather.
    assert transfers["ordinary"].end_ns == 1020
    assert transfers["gradient"].end_ns == 2120
    assert transfers["weight"].end_ns == 2220
    assert result.makespan_ns == 2230


def test_transfer_recipes_round_trip_and_change_program_identity():
    program, _, _ = case()
    assert LocalMotionProgram.from_json(program.to_json()) == program
    ordinary = replace(
        program,
        alias_groups=tuple(replace(a, transfer=None) for a in program.alias_groups),
    )
    assert ordinary.digest != program.digest
    assert "transfer" not in ordinary.alias_groups[0].to_dict()


def test_retained_writeback_refuses_an_ordered_eviction_recipe():
    spec = recipe()
    spec = replace(
        spec,
        evict=(replace(spec.evict[0], submission_ordered=True), spec.evict[1]),
    )
    program, schedule, config = case(fetching=False, evicting=True, evict_recipe=spec)
    schedule = replace(
        schedule,
        actions=(MemoryAction("entry", "gradient", MemoryActionKind.WRITE_BACK),),
        final_residency=(ResidencySpec("gradient", MemoryLocation.DEVICE),),
    )
    with pytest.raises(SimulationInfeasibleError):
        simulate(program, schedule, config=config)


def test_pressurefit_uses_the_complete_isolated_recipe_cost():
    program, _, config = case()
    template = index_simulation_template(program, (), config)
    function = simulator_api().localmotion_transfer_duration_ns
    function.argtypes = [
        ctypes.POINTER(CProgram),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    function.restype = ctypes.c_int
    duration = ctypes.c_uint64()
    assert (
        function(ctypes.byref(template.program), 0, 0, G, ctypes.byref(duration)) == 0
    )
    assert duration.value == 160
    assert (
        function(ctypes.byref(template.program), 0, 1, G, ctypes.byref(duration)) == 0
    )
    assert duration.value == 180


def _shard_fetches(*, gather=200, pipeline=True, plain_middle=False, rates=None):
    program, _, config = case()
    names = ("first", "next", "last")
    spec = recipe(gather=gather)
    copy, collective = spec.fetch
    if rates is not None:
        collective = replace(collective, timing_class="gather", copy_overlap=rates)
    spec = replace(
        spec,
        fetch=(copy, replace(collective, submission_ordered=True, pipelined=pipeline)),
    )
    aliases = tuple(
        AliasGroupSpec(name, "gpu", 100)
        if plain_middle and name == "next"
        else AliasGroupSpec(name, "gpu", 400, transfer=spec)
        for name in names
    )
    program = replace(
        program,
        alias_groups=aliases,
        objects=tuple(
            ObjectSpec(a.alias_group_id, a.alias_group_id, 0, a.size_bytes)
            for a in aliases
        ),
        tasks=(program.tasks[0], replace(program.tasks[1], inputs=names)),
    )
    schedule = MemorySchedule(
        tuple(ResidencySpec(name, MemoryLocation.SPILL) for name in names),
        tuple(MemoryAction("entry", name, MemoryActionKind.FETCH) for name in names),
        tuple(ResidencySpec(name, MemoryLocation.DEVICE) for name in names),
    )
    config = replace(
        config,
        spill_capacity_bytes=300,
        devices=(replace(config.devices[0], capacity_bytes=1200),),
    )
    assert LocalMotionProgram.from_json(program.to_json()) == program
    return simulate(program, schedule, config=config)


@pytest.mark.parametrize(
    "gather,starts,ends",
    [(200, [0, 100, 300], [300, 500, 700]), (60, [0, 100, 200], [160, 260, 360])],
)
def test_pipeline_overlaps_one_copy_and_waits_for_full_weight(gather, starts, ends):
    result = _shard_fetches(gather=gather)
    assert [t.start_ns for t in result.transfer_intervals] == starts
    assert [t.end_ns for t in result.transfer_intervals] == ends
    assert result.task_intervals[-1].start_ns == ends[-1]
    assert sorted(result.transfer_phases) == sorted(
        phase
        for i, (start, end) in enumerate(zip(starts, ends, strict=True))
        for phase in ((i, 0, start, start + 100), (i, 1, end - gather, end))
    )
    serial = _shard_fetches(gather=gather, pipeline=False)
    assert serial.task_intervals[-1].start_ns == 3 * (100 + gather)
    assert serial.device_peaks == result.device_peaks
    assert serial.spill_peak_bytes == result.spill_peak_bytes


def test_plain_fetch_may_overlap_but_cannot_overtake_gather():
    result = _shard_fetches(plain_middle=True)
    assert [(t.start_ns, t.end_ns) for t in result.transfer_intervals] == [
        (0, 300),
        (100, 300),
        (300, 600),
    ]


def test_pipeline_requires_terminal_ordered_gather_after_copy():
    spec = recipe()
    copy, collective = spec.fetch
    with pytest.raises(ValidationError, match="ordered collective"):
        replace(collective, pipelined=True)
    split = replace(collective, pipelined=True, submission_ordered=True)
    for changes in (
        dict(fetch=(split,)),
        dict(fetch=(copy, split, copy)),
        dict(evict=(copy, split)),
    ):
        with pytest.raises(ValidationError, match="terminal collective"):
            replace(spec, **changes)


def test_pipelined_fetch_and_collective_each_resume_at_full_rate():
    # Each of the first two gathers does 100 ns of work during a 200 ns
    # half-rate copy, then finishes its remaining 100 ns alone.
    rates = CopyOverlapRates(fetch=0.5, during_fetch=0.5)
    result = _shard_fetches(rates=rates)
    assert [t.end_ns for t in result.transfer_intervals] == [400, 700, 900]
    assert sorted(result.transfer_phases) == [
        (0, 0, 0, 100),
        (0, 1, 100, 400),
        (1, 0, 100, 300),
        (1, 1, 400, 700),
        (2, 0, 400, 600),
        (2, 1, 700, 900),
    ]
    serial = _shard_fetches(pipeline=False, rates=rates)
    assert [t.end_ns for t in serial.transfer_intervals] == [300, 600, 900]


def test_standalone_collective_uses_the_two_way_rates_then_releases_both_lanes():
    plain = TransferSpec(
        100, (TransferPhase("copy", 100),), (TransferPhase("copy", 100),)
    )
    program, schedule, config = case(
        evicting=True, fetch_recipe=plain, evict_recipe=plain
    )
    rates = CopyOverlapRates(
        concurrent_fetch=0.5, concurrent_evict=0.5, during_both=0.5
    )
    collective = TaskResourcePhase(100, "queue", "scatter", 100, copy_overlap=rates)
    op = TaskCost("phase", 100, 0, "v1", (collective,))
    entry, consumer = program.tasks
    phase = TaskSpec(
        "reduce",
        ResourceSpec("gpu", ResourceKind.COMMUNICATION),
        "phase",
        dependencies=("entry",),
    )
    program = replace(
        program,
        tasks=(entry, phase, consumer),
        measurements=(*program.measurements, op),
    )
    assert LocalMotionProgram.from_json(program.to_json()) == program
    result = simulate(program, schedule, config=config)
    # At .25 B/ns for 200 ns, each lane moves 50 B. The two-way baseline
    # then moves the remaining 50 B at .5 B/ns.
    assert result.task_intervals[1].end_ns == 200
    assert [t.end_ns for t in result.transfer_intervals] == [300, 300]
