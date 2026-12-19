"""Collective completion is a task dependency, with costs supplied at planning."""

from dataclasses import replace

import pytest

from localmotion import (
    CommunicationInfo,
    MeasuredProgram,
    Measurements,
    MemoryBudgets,
    Parallelism,
    Plan,
    Program,
    TaskMeasurement,
    apply_measurements,
    plan_program,
    write_report,
)
from localmotion.artifacts.program import TaskDefinition
from localmotion.communication.overlap import overlap_routes
from localmotion.communication.requests import collective_requests
from localmotion.ir import (
    AliasGroupSpec,
    CopyOverlapRates,
    DeviceSpec,
    MemoryLocation,
    MutationSpec,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskOverlapCost,
    TaskSpec,
)
from localmotion.reporting.rows import task_rows

from ._example import options


def collective_program(workspace=None):
    compute = ResourceSpec("rank0", ResourceKind.COMPUTE)
    communication = ResourceSpec("rank0", ResourceKind.COMMUNICATION)
    return Program(
        devices=(DeviceSpec("rank0"),),
        alias_groups=tuple(
            AliasGroupSpec(name, "rank0", size)
            for name, size in (
                ("weight", 64),
                ("partial", 32),
                ("reduced", 16),
            )
        ),
        objects=tuple(
            ObjectSpec(name, name, 0, size)
            for name, size in (
                ("weight", 64),
                ("partial", 32),
                ("reduced", 16),
            )
        ),
        tasks=(
            TaskSpec(
                "begin",
                ResourceSpec("rank0", ResourceKind.CONTROL),
                "begin",
                requires_entrypoint=False,
            ),
            TaskSpec(
                "projection",
                compute,
                "projection",
                dependencies=("begin",),
                inputs=("weight",),
                outputs=("partial",),
            ),
            TaskSpec(
                "reduce",
                communication,
                "reduce",
                dependencies=("projection",),
                inputs=("partial",),
                outputs=("reduced",),
            ),
            TaskSpec(
                "tail",
                compute,
                "tail",
                dependencies=("projection",),
                inputs=("weight",),
            ),
            TaskSpec(
                "consume",
                compute,
                "consume",
                dependencies=("reduce", "tail"),
                inputs=("reduced", "weight"),
            ),
        ),
        task_definitions=(
            *(
                TaskDefinition(name, name, 0)
                for name in ("begin", "projection", "tail", "consume")
            ),
            TaskDefinition("reduce", "reduce", workspace),
        ),
        initial_residency=(ResidencySpec("weight", MemoryLocation.SPILL),),
        parallelism=Parallelism.dp(ranks_per_replica=2, min_shard_bytes=0),
        setup={"hardware": "fixture"},
        bindings={
            "kind": "forward",
            "weight_shards": {},
            "collective_tasks": {
                "reduce": {
                    "operation": "reduce_scatter",
                    "groups": ((1, 0),),
                    "tensor_bytes": 32,
                    "dtype": "torch.float32",
                },
            },
        },
    )


def compute_measurements():
    return Measurements(
        setup={"hardware": "fixture"},
        fixed_device_bytes=0,
        metadata={"memory_kind": "static"},
        tasks={
            "begin": TaskMeasurement(0),
            "projection": TaskMeasurement(2e-6),
            "tail": TaskMeasurement(20e-6),
            "consume": TaskMeasurement(3e-6),
        },
    )


def communication(duration):
    topology = {"node0": (0, 1)}
    return CommunicationInfo(
        1e9,
        1e9,
        fixed_device_bytes=0,
        topology=topology,
        measurements=(
            {
                "operation": "reduce_scatter",
                "ranks": (1, 0),
                "tensor_bytes": 32,
                "dtype": "torch.float32",
                "duration_seconds": duration,
                "setup": {"hardware": "fixture"},
                "topology": topology,
            },
        ),
    )


def test_collective_memory_can_be_deferred_to_communication_info():
    source = collective_program()
    measurements = compute_measurements()
    deferred = apply_measurements(source, measurements)
    assert deferred.task_measurements["reduce"].workspace_bytes is None
    with pytest.raises(ValueError, match="incomplete communication memory"):
        deferred._costed_ir(communication(1e-6))
    measurements.tasks["reduce"] = TaskMeasurement(workspace_bytes=8)
    result = apply_measurements(source, measurements)
    assert result.task_measurements["reduce"].duration_seconds is None
    assert "reduce" in result.estimated_memory
    with pytest.raises(ValueError, match="require CommunicationInfo"):
        result._costed_ir()
    measurements.tasks["reduce"] = TaskMeasurement(1e-6, 8)
    with pytest.raises(ValueError, match="through CommunicationInfo"):
        apply_measurements(source, measurements)


def test_planning_charges_standalone_collective_interference_only_during_overlap(
    tmp_path,
):
    source = collective_program(workspace=8)
    info = communication(20e-6)
    (route,) = overlap_routes(source, info)
    values = compute_measurements()
    values.tasks["tail"] = replace(
        values.tasks["tail"],
        overlap_costs=(TaskOverlapCost(route.timing_class, route.bytes, 0.5, 0.5),),
    )
    plan = plan_program(
        apply_measurements(source, values),
        memory_budgets=MemoryBudgets(256, 1024),
        communication_info=info,
        search_options=options(),
    )
    plan.save(tmp_path / "paired.lm")
    loaded = Plan.load(tmp_path / "paired.lm")
    times = {row.task_id: row for row in loaded.timeline.task_intervals}
    for key in ("tail", "reduce"):
        assert times[key].end_ns - times[key].start_ns == 40_000
    assert times["consume"].end_ns - times["consume"].start_ns == 3_000


def test_standalone_overlap_prices_extra_time_against_the_current_baseline(tmp_path):
    source = collective_program(workspace=8)
    (route,) = overlap_routes(source, communication(20e-6))
    values = compute_measurements()

    def peer(reference, paired):
        return {
            "rates": [0.5, reference / paired],
            "trials": {
                "transfer": [{"transfer_median_ns": reference}],
                "both": [
                    {"interior_median_ns": time}
                    for time in (None, paired, paired, 1_000_000)
                ],
            },
        }

    # The worst slowdown ratio and the largest increase belong to different
    # ranks. Reprice a single call using the largest supported increase, 5 us.
    observation = {
        "timing_class": route.timing_class,
        "bytes": route.bytes,
        "per_rank": [peer(500, 2_500), peer(5_000, 10_000)],
    }
    raw = TaskOverlapCost(route.timing_class, route.bytes, 0.5, 0.2)
    values.tasks["tail"] = replace(
        values.tasks["tail"],
        overlap_costs=(raw,),
        metadata={"overlap_calibration": {"observations": [observation]}},
    )
    measured = apply_measurements(source, values)
    measured.save(tmp_path / "measured.lm")
    measured = MeasuredProgram.load(tmp_path / "measured.lm")
    for duration in (10_000, 20_000):
        plan = plan_program(
            measured,
            memory_budgets=MemoryBudgets(256, 1024),
            communication_info=communication(duration * 1e-9),
            search_options=options(),
        )
        plan.save(tmp_path / "priced.lm")
        loaded = Plan.load(tmp_path / "priced.lm")
        times = {row.task_id: row for row in loaded.timeline.task_intervals}
        # The simulator rounds progress to whole nanoseconds.
        assert times["reduce"].end_ns - times["reduce"].start_ns == pytest.approx(
            duration + 5000, abs=1
        )
        assert times["tail"].end_ns - times["tail"].start_ns == pytest.approx(
            20_000 + (duration + 5000) // 2, abs=1
        )
        assert loaded.measured_program.task_measurements["tail"].overlap_costs == (raw,)


def test_planning_prices_completion_and_retains_buffers_until_consumed(tmp_path):
    source = collective_program(workspace=8)
    measured = apply_measurements(source, compute_measurements())
    measured.save(tmp_path / "measured.lm")
    measured = MeasuredProgram.load(tmp_path / "measured.lm")
    assert measured.task_measurements["reduce"].duration_seconds is None
    assert collective_requests(source, None)[0].ranks == (1, 0)
    results = [
        plan_program(
            measured,
            memory_budgets=MemoryBudgets(256, 1024),
            communication_info=communication(duration),
            search_options=options(),
        )
        for duration in (10e-6, 40e-6)
    ]
    for result, duration in zip(results, (10e-6, 40e-6), strict=True):
        measurements = {
            row.measurement_id: row for row in result._costed_program.measurements
        }
        assert measurements["reduce"].runtime_ns == round(duration * 1e9)
        assert measurements["reduce"].workspace_bytes == 8
        (phase,) = measurements["reduce"].resource_phases
        assert phase.resource == "sharded_collectives"
        (route,) = overlap_routes(source, communication(duration))
        assert route.standalone
        assert phase.timing_class == route.timing_class
        assert phase.bytes == route.bytes == 16
        intervals = {row.task_id: row for row in result.timeline.task_intervals}
        assert intervals["reduce"].start_ns >= intervals["projection"].end_ns
        assert intervals["consume"].start_ns >= intervals["reduce"].end_ns
        assert intervals["consume"].start_ns >= intervals["tail"].end_ns
        # Inputs, output and scratch of an in-flight reduction all consume GPU
        # capacity; changing its timing changes the simulation without measurement.
        assert intervals["reduce"].start_ns < intervals["tail"].end_ns
        assert intervals["tail"].start_ns < intervals["reduce"].end_ns
        assert result.summary["execution_peak_bytes"] == 64 + 32 + 16 + 8
        row = next(row for row in task_rows(result) if row["task_id"] == "reduce")
        assert row["resource"] == "communication"
        assert row["collective_cost_source"] == "measurement"
        assert row["collective_ring_equivalent_bytes"] == 16
        result.save(tmp_path / "plan.lm")
        assert Plan.load(tmp_path / "plan.lm").summary == result.summary
    assert (
        results[1].summary["duration_seconds"] > results[0].summary["duration_seconds"]
    )
    write_report(results[0], tmp_path / "report")
    assert (tmp_path / "report" / "timeline.svg").exists()


def test_inplace_weight_publication_waits_for_update_without_duplicate_full_storage():
    source = collective_program(workspace=8)
    source = replace(
        source,
        objects=(*source.objects, ObjectSpec("owned_weight", "weight", 0, 32)),
        tasks=(
            *source.tasks[:-1],
            replace(
                source.tasks[-1],
                inputs=("reduced", "owned_weight"),
                mutations=(MutationSpec("owned_weight"),),
            ),
            TaskSpec(
                "publish",
                ResourceSpec("rank0", ResourceKind.COMMUNICATION),
                "gather",
                dependencies=("consume",),
                inputs=("owned_weight", "weight"),
                mutations=(MutationSpec("weight"),),
            ),
        ),
        task_definitions=(
            *source.task_definitions,
            TaskDefinition("gather", "gather", 0),
        ),
        bindings={
            **source.bindings,
            "collective_tasks": {
                **source.bindings["collective_tasks"],
                "gather": {
                    "operation": "all_gather",
                    "groups": ((1, 0),),
                    "tensor_bytes": 64,
                    "dtype": "torch.float32",
                    "inplace": True,
                },
            },
        },
    )
    info = replace(
        communication(10e-6),
        scale_up_bytes_per_second=1e9,
        scale_up_latency_seconds=0,
    )
    plan = plan_program(
        apply_measurements(source, compute_measurements()),
        memory_budgets=MemoryBudgets(256, 1024),
        communication_info=info,
        search_options=options(),
    )
    times = {row.task_id: row for row in plan.timeline.task_intervals}
    assert times["publish"].start_ns >= times["consume"].end_ns
    assert plan.summary["execution_peak_bytes"] == 120
    with pytest.raises(ValueError, match="in-place gather views"):
        replace(
            source,
            objects=tuple(
                replace(item, size_bytes=16)
                if item.object_id == "owned_weight"
                else item
                for item in source.objects
            ),
        )


def test_collective_descriptions_must_match_local_task_and_group_geometry():
    source = collective_program(workspace=0)
    with pytest.raises(ValueError, match="compute or communication resource"):
        replace(
            source,
            tasks=tuple(
                replace(task, resource=ResourceSpec("rank0", ResourceKind.CONTROL))
                if task.task_id == "reduce"
                else task
                for task in source.tasks
            ),
        )
    description = source.bindings["collective_tasks"]["reduce"]
    with pytest.raises(ValueError, match="cover logical ranks"):
        replace(
            source,
            bindings={
                **source.bindings,
                "collective_tasks": {
                    "reduce": {**description, "groups": ((0, 2),)},
                },
            },
        )
    with pytest.raises(ValueError, match="bytes disagree"):
        replace(
            source,
            bindings={
                **source.bindings,
                "collective_tasks": {
                    "reduce": {**description, "tensor_bytes": 64},
                },
            },
        )


def test_copy_overlap_is_bound_to_matched_observations_and_survives_plan_io(tmp_path):
    source = collective_program(workspace=8)
    measured = apply_measurements(source, compute_measurements())
    rates = CopyOverlapRates(fetch=0.6, during_fetch=0.8)
    info = communication(10e-6)
    row = dict(info.measurements[0], copy_overlap=rates.to_dict())
    # The same message on another ordered group must not inherit these rates.
    other = dict(row, ranks=(0, 1), copy_overlap=CopyOverlapRates(evict=0.4).to_dict())
    calibrated = replace(info, measurements=(row, other))
    calibrated.save(tmp_path / "communication.lm")
    result = plan_program(
        measured,
        memory_budgets=MemoryBudgets(256, 1024),
        communication_info=CommunicationInfo.load(tmp_path / "communication.lm"),
        search_options=options(),
    )
    result.save(tmp_path / "plan.lm")
    restored = Plan.load(tmp_path / "plan.lm")
    (scatter,) = (
        m for m in restored._costed_program.measurements if m.measurement_id == "reduce"
    )
    assert scatter.resource_phases[0].copy_overlap == rates
    assert restored.timeline.makespan_ns == result.timeline.makespan_ns
    with pytest.raises(ValueError, match="during_fetch"):
        replace(
            info,
            measurements=(
                {**row, "copy_overlap": dict(rates.to_dict(), during_fetch=0)},
            ),
        )
