"""Different GPU schedules must agree before collective execution is admitted."""

from dataclasses import replace

import pytest

from localmotion import (
    CommunicationInfo,
    MemoryBudgets,
    Plan,
    apply_measurements,
    plan_program,
)
from localmotion.artifacts import Program, TaskDefinition
from localmotion.artifacts.measurements import Measurements, TaskMeasurement
from localmotion.errors import PlanSearchExhaustedError
from localmotion.ir import (
    AliasGroupSpec,
    DeviceSpec,
    MemoryAction,
    MemoryActionKind,
    MemoryLocation,
    MemorySchedule,
    ObjectRole,
    ObjectSpec,
    Persistence,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskSpec,
)
from localmotion.parallelism import Parallelism
from localmotion.planning.collectives import collective_sequence
from localmotion.planning.coordination import coordinate_plans
from localmotion.planning.costs import simulation_inputs
from localmotion.planning.memory_search.admission.layout import (
    build_fixed_layout_admission,
)
from localmotion.planning.memory_search.result import ProgramPlanResult
from localmotion.simulator import simulate
from localmotion.task.allocations.contract import TaskAllocationContract
from localmotion.task.allocations.events import TaskAllocationEvent as Event
from localmotion.task.allocations.events import TaskAllocationOperation as Op
from localmotion.task.layout import (
    ExecutableRootAllocation,
    reconcile_compiled_task_layout,
)
from localmotion.task.measurements import TaskObservation
from localmotion.task.storage import (
    OutputView,
    StorageRoot,
    StorageRootKind,
    TaskStorageContract,
)

from ._example import options


def worker_plan(
    gpu,
    *,
    size,
    workspace,
    duration,
    order,
    serial=False,
    capacity=4096,
    activations=0,
    alias_prefix="",
):
    """Two read-only sharded weights, local workspace, explicit fetch order."""
    storage = TaskStorageContract.build((), (), ())
    act_ids = tuple(f"act_{i}" for i in range(activations))
    trace_b = (
        Event(0, Op.ALLOCATE, workspace, workspace),
        Event(0, Op.FREE, workspace, workspace),
    )
    trace_a = (
        Event(0, Op.ALLOCATE, workspace, workspace),
        Event(0, Op.FREE, workspace, workspace),
        *(
            Event(
                i + 1,
                Op.ALLOCATE,
                64,
                64,
                output_leaf_indices=(i,),
                output_view_offsets=(0,),
            )
            for i in range(activations)
        ),
    )
    storage_a = TaskStorageContract.build(
        tuple(
            StorageRoot(i, StorageRootKind.FRESH, None, f"n{i}", "op", 0, 64)
            for i in range(activations)
        ),
        tuple(
            OutputView(i, i, 0, 64, (16,), (1,), "torch.float32", "torch.strided")
            for i in range(activations)
        ),
        (),
    )
    measurement_b = TaskObservation(
        duration,
        workspace,
        workspace,
        (),
        (duration,),
        "static",
        allocation_trace=trace_b,
    )
    measurement_a = TaskObservation(
        duration,
        workspace,
        workspace,
        (),
        (duration,),
        "static",
        allocation_trace=trace_a,
    )
    memory_b = {
        "memory_kind": "static",
        "allocation_trace": [event.to_dict() for event in trace_b],
        "allocation_contract": TaskAllocationContract.capture(
            trace_b, storage
        ).to_dict(),
        "compiled_layout": reconcile_compiled_task_layout(
            storage, measurement_b
        ).identity(),
        "output_input_bindings": [],
        "off_device_output_leaves": [],
    }
    roots_a = tuple(ExecutableRootAllocation(i, 64) for i in range(activations))
    memory_a = {
        "memory_kind": "static",
        "allocation_trace": [event.to_dict() for event in trace_a],
        "allocation_contract": TaskAllocationContract.capture(
            trace_a, storage_a
        ).to_dict(),
        "compiled_layout": reconcile_compiled_task_layout(
            storage_a, measurement_a, root_allocations=roots_a
        ).identity(),
        "output_input_bindings": [],
        "off_device_output_leaves": [],
    }
    compute = ResourceSpec("gpu", ResourceKind.COMPUTE)
    weight_ids = {name: f"{alias_prefix}{name}" for name in ("a", "b")}
    gpu_a = f"{gpu}_a" if activations else gpu
    entries = tuple(
        ResidencySpec(weight_ids[name], MemoryLocation.SPILL) for name in ("a", "b")
    )
    program = Program(
        devices=(DeviceSpec("gpu"),),
        alias_groups=tuple(
            AliasGroupSpec(weight_ids[name], "gpu", size, retain_spill_copy=True)
            for name in ("a", "b")
        )
        + tuple(AliasGroupSpec(act, "gpu", 64) for act in act_ids),
        objects=tuple(
            ObjectSpec(weight_ids[name], weight_ids[name], 0, size)
            for name in ("a", "b")
        )
        + tuple(
            ObjectSpec(
                act,
                act,
                0,
                64,
                role=ObjectRole.ACTIVATION,
                persistence=Persistence.STEP,
            )
            for act in act_ids
        ),
        tasks=(
            TaskSpec(
                "begin",
                compute,
                "invocation_start",
                phase="control",
                requires_entrypoint=False,
            ),
            TaskSpec(
                "compute_a",
                compute,
                gpu_a,
                inputs=(weight_ids["a"],),
                outputs=act_ids,
                dependencies=("begin",),
            ),
            TaskSpec(
                "compute_b",
                compute,
                gpu,
                inputs=(weight_ids["b"], *act_ids),
                dependencies=("compute_a",),
            ),
        ),
        task_definitions=(
            TaskDefinition("invocation_start", "start", 0),
            TaskDefinition(gpu, gpu),
            *((TaskDefinition(gpu_a, gpu_a),) if activations else ()),
        ),
        initial_residency=entries,
        final_residency=entries,
        setup={"gpu": gpu},
        parallelism=Parallelism.dp(ranks_per_replica=2, min_shard_bytes=0),
        executables={
            gpu: gpu.encode(),
            **({gpu_a: gpu_a.encode()} if activations else {}),
        },
        bindings={
            "kind": "forward",
            "registrations": [
                {"name": name, "object_id": weight_ids[name], "parameter": True}
                for name in ("a", "b")
            ],
            "entrypoints": [
                {
                    "task_id": "compute_a",
                    "input_slots": [],
                    "output_slots": [
                        {"leaf_index": i, "object_id": act}
                        for i, act in enumerate(act_ids)
                    ],
                },
                {"task_id": "compute_b", "input_slots": [], "output_slots": []},
            ],
            "manifests": {
                gpu: {"storage_contract": storage.to_dict(), "root_allocations": []},
                **(
                    {
                        gpu_a: {
                            "storage_contract": storage_a.to_dict(),
                            "root_allocations": [
                                {"root_id": i, "requested_bytes": 64}
                                for i in range(activations)
                            ],
                        }
                    }
                    if activations
                    else {}
                ),
            },
            "weight_shards": {
                weight_ids[name]: {
                    "groups": ((0, 1),),
                    "shard_bytes": size // 2,
                    "logical_bytes": size,
                    "padded_bytes": size,
                    "dtype": "torch.uint8",
                }
                for name in ("a", "b")
            },
        },
    )
    measurements = Measurements(
        tasks={
            "invocation_start": TaskMeasurement(
                0, 0, metadata={"memory_kind": "static"}
            ),
            gpu: TaskMeasurement(duration / 1e9, workspace, metadata=memory_b),
            **(
                {
                    gpu_a: TaskMeasurement(
                        duration / 1e9,
                        workspace,
                        metadata=memory_a,
                    )
                }
                if activations
                else {}
            ),
        },
        fixed_device_bytes=0,
        setup=program.setup,
        metadata={"memory_kind": "static"},
    )
    info = CommunicationInfo(
        1e9,
        1e9,
        fixed_device_bytes=0,
        topology={"workers": (0, 1)},
        scale_up_bytes_per_second=1e9,
        scale_up_latency_seconds=1e-6,
        metadata={"memory_kind": "static"},
        measurements=(
            {
                "operation": "all_gather",
                "ranks": (0, 1),
                "tensor_bytes": size,
                "dtype": "torch.uint8",
                "inplace": True,
                "setup": program.setup,
                "topology": {"workers": (0, 1)},
                "memory": {"workspace_bytes": 0, "memory_kind": "static"},
            },
        ),
    )
    base = plan_program(
        apply_measurements(program, measurements),
        memory_budgets=MemoryBudgets(capacity, 4096),
        communication_info=info,
        search_options=options(),
    )
    assert base.memory_layout is not None
    schedule = MemorySchedule(
        entries,
        tuple(
            MemoryAction("begin", weight_ids[name], MemoryActionKind.FETCH)
            for name in order
        )
        + tuple(
            MemoryAction("compute_" + name, weight_ids[name], MemoryActionKind.RELEASE)
            for name in ("a", "b")
        )
        + tuple(
            MemoryAction("compute_b", act, MemoryActionKind.RELEASE) for act in act_ids
        ),
        entries,
    )
    if serial:
        schedule = replace(
            schedule,
            actions=(
                MemoryAction("begin", weight_ids["a"], MemoryActionKind.FETCH),
                MemoryAction("compute_a", weight_ids["a"], MemoryActionKind.RELEASE),
                MemoryAction("compute_a", weight_ids["b"], MemoryActionKind.FETCH),
                MemoryAction("compute_b", weight_ids["b"], MemoryActionKind.RELEASE),
                *(
                    MemoryAction("compute_b", act, MemoryActionKind.RELEASE)
                    for act in act_ids
                ),
            ),
        )
    costed, config = simulation_inputs(base.measured_program, base.memory_budgets, info)
    result = ProgramPlanResult(
        costed,
        options(),
        entries,
        entries,
        config,
        schedule,
        (),
        simulate(costed, schedule, config=config),
        base.diagnostics,
    )
    certified = build_fixed_layout_admission(result, base._admission_facts)
    return replace(
        base,
        schedule=schedule,
        timeline=certified.simulation,
        memory_layout=certified.layout,
    )


@pytest.fixture
def workers():
    return {
        0: worker_plan(
            "fast", size=256, workspace=256, duration=1000, order=("a", "b")
        ),
        1: worker_plan(
            "slow", size=256, workspace=512, duration=2000, order=("b", "a")
        ),
    }


def test_common_schedule_keeps_local_kernels_costs_and_physical_admission(
    workers, tmp_path
):
    assert collective_sequence(workers[0]) != collective_sequence(workers[1])
    result = coordinate_plans(workers)
    assert collective_sequence(result[0]) == collective_sequence(result[1])
    assert result[0].schedule == result[1].schedule
    assert result[0].timeline.makespan_ns != result[1].timeline.makespan_ns
    assert (
        result[0].memory_layout.required_bytes != result[1].memory_layout.required_bytes
    )
    for rank, plan in result.items():
        original = workers[rank]
        assert plan.program is original.program
        assert plan.measured_program is original.measured_program
        assert plan._admission_facts is original._admission_facts
        assert plan.memory_layout.program_digest == original._costed_program.digest
        assert plan.memory_layout.schedule_digest == plan.schedule.digest
        assert not plan.simulation_only_reasons
        path = tmp_path / f"worker-{rank}.lm"
        plan.save(path)
        loaded = Plan.load(path)
        assert loaded.memory_layout == plan.memory_layout
        assert loaded.diagnostics == plan.diagnostics
    assert coordinate_plans(result) == result


def test_compatible_collectives_preserve_different_local_schedules():
    prefetched = worker_plan(
        "fast", size=256, workspace=256, duration=1000, order=("a", "b")
    )
    serial = worker_plan(
        "small",
        size=256,
        workspace=512,
        duration=2000,
        order=("a", "b"),
        serial=True,
        capacity=768,
    )
    # One worker prefetches both weights; the other cannot fit that schedule.
    # Matching gather order is sufficient, even with sharded parameters. Keep
    # each admitted schedule and layout instead of forcing common boundaries.
    assert prefetched.schedule != serial.schedule
    assert collective_sequence(prefetched) == collective_sequence(serial)
    result = coordinate_plans({0: prefetched, 1: serial})
    assert result[0] is prefetched
    assert result[1] is serial


def test_accumulation_paths_coordinate_even_when_fresh_collectives_already_match(
    workers,
):
    def backward(plan, accumulated):
        return replace(
            plan,
            measured_program=replace(
                plan.measured_program,
                program=replace(
                    plan.program,
                    bindings={
                        **plan.program.bindings,
                        "kind": "forward_backward",
                        "distributed_training_lowered": "gradients",
                        "accumulate_gradients": accumulated,
                    },
                ),
            ),
        )

    common = coordinate_plans(workers)
    accumulated = {rank: backward(plan, True) for rank, plan in workers.items()}
    paths = {
        rank: replace(backward(common[rank], False), _accumulation_plan=plan)
        for rank, plan in accumulated.items()
    }
    result = coordinate_plans(paths)
    assert collective_sequence(result[0]) == collective_sequence(result[1])
    assert collective_sequence(result[0]._accumulation_plan) == collective_sequence(
        result[1]._accumulation_plan
    )
    assert result[0]._accumulation_plan.program is accumulated[0].program


def test_common_schedule_must_fit_the_smaller_worker():
    large = worker_plan(
        "large", size=256, workspace=256, duration=1000, order=("b", "a")
    )
    small = worker_plan(
        "small",
        size=256,
        workspace=512,
        duration=2000,
        order=("a", "b"),
        serial=True,
        capacity=768,
    )
    assert collective_sequence(large) != collective_sequence(small)
    result = coordinate_plans({0: large, 1: small})
    # Prefetching both weights needs 1024 bytes on the small GPU; its serial
    # schedule needs exactly 768. Only the latter can coordinate both workers.
    assert result[0].schedule == small.schedule
    assert result[1] is small
    assert result[1].memory_layout.required_bytes == 768


def test_no_common_candidate_is_search_exhaustion_not_an_infeasibility_proof(workers):
    other = workers[1]
    # A different task graph cannot inherit boundaries merely because its
    # ordinal alias names look the same.
    tasks = tuple(
        replace(t, phase="different") if t.task_id == "compute_a" else t
        for t in other._costed_program.tasks
    )
    changed = replace(
        other,
        _costed_program=replace(other._costed_program, tasks=tasks),
        memory_layout=None,
        _admission_facts=None,
    )
    with pytest.raises(
        PlanSearchExhaustedError, match="no searched schedule"
    ) as caught:
        coordinate_plans({0: workers[0], 1: changed})
    assert all("topology" in str(row) for row in caught.value.diagnostics)


def test_worker_names_are_not_rebound_to_a_different_group(workers):
    from localmotion.training.preparation.planning.coordination import (
        coordinate_workers,
    )
    from localmotion.training.preparation.planning.records import WorkerPlans

    originals = {rank: {"local": plan} for rank, plan in workers.items()}
    uses = dict.fromkeys(workers, WorkerPlans("local", None))
    names = WorkerPlans("coordinated", None)
    selected = coordinate_workers(uses, originals, names)
    assert selected == dict.fromkeys(workers, names)
    for rank in workers:
        assert originals[rank]["local"] is workers[rank]
    first = {rank: originals[rank]["coordinated"] for rank in workers}
    coordinate_workers(uses, originals, names)
    assert all(originals[rank]["coordinated"] is first[rank] for rank in workers)


def test_common_schedule_projects_across_rank_private_activation_differences():
    fast = worker_plan(
        "fast",
        size=256,
        workspace=256,
        duration=1000,
        order=("a", "b"),
        activations=1,
        alias_prefix="w0_",
    )
    slow = worker_plan(
        "slow",
        size=256,
        workspace=512,
        duration=2000,
        order=("b", "a"),
        activations=3,
        alias_prefix="w1_",
    )
    assert collective_sequence(fast) != collective_sequence(slow)
    result = coordinate_plans({0: fast, 1: slow})
    assert collective_sequence(result[0]) == collective_sequence(result[1])
    for rank, plan in result.items():
        original = fast if rank == 0 else slow
        assert plan.program is original.program
        assert plan.memory_layout.program_digest == original._costed_program.digest
        assert plan.memory_layout.schedule_digest == plan.schedule.digest
        assert not plan.simulation_only_reasons
