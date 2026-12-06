"""Small reusable LocalMotionProgram fixtures for benchmarking tests."""

from __future__ import annotations

from engine_tests.offline._costed_fixture import split_costed_program
from localmotion import apply_measurements
from localmotion.ir import (
    AliasGroupSpec,
    DeviceSpec,
    LocalMotionProgram,
    MemoryLocation,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskCost,
    TaskSpec,
)
from localmotion.planning.memory_search import AdmissionFacts, TaskAdmissionSpec
from localmotion.planning.memory_search.program import LocalMotionPlanningProblem
from localmotion.simulator import SimulationConfig
from tests.tools.planning._measured import measured


def problem() -> LocalMotionPlanningProblem:
    program = LocalMotionProgram(
        devices=(DeviceSpec("cuda_0"),),
        alias_groups=(AliasGroupSpec("state", "cuda_0", 64, retain_spill_copy=True),),
        objects=(ObjectSpec("state_object", "state", 0, 64),),
        measurements=(TaskCost("measure", 10, 0, "abi"),),
        tasks=(
            TaskSpec(
                "task",
                ResourceSpec("cuda_0", ResourceKind.COMPUTE),
                "measure",
                inputs=("state_object",),
            ),
        ),
    )
    return LocalMotionPlanningProblem(
        role="step",
        program=program,
        initial_residency=(ResidencySpec("state", MemoryLocation.DEVICE),),
        final_residency=(ResidencySpec("state", MemoryLocation.SPILL),),
        simulation_config=SimulationConfig.single_device(
            "cuda_0",
            device_capacity_bytes=96,
            spill_capacity_bytes=1_024,
            fetch_solo_bandwidth_bytes_per_second=1_000_000,
            fetch_concurrent_bandwidth_bytes_per_second=(1_000_000),
            evict_solo_bandwidth_bytes_per_second=2_000_000,
            evict_concurrent_bandwidth_bytes_per_second=(2_000_000),
        ),
        admission_facts=AdmissionFacts(
            "cuda_0",
            192,
            96,
            1,
            (TaskAdmissionSpec("task"),),
        ),
        source_execution_budget_bytes=224,
        maximum_execution_budget_bytes=512,
        maximum_spill_budget_bytes=2_048,
        fixed_execution_bytes=32,
        object_reserve_bytes=96,
        dynamic_scratch_reserve_bytes=0,
    )


def _fixture():
    source = problem()
    program, measurements = split_costed_program(
        source.program,
        initial_residency=source.initial_residency,
        final_residency=source.final_residency,
        fixed_device_bytes=source.fixed_execution_bytes,
    )
    return measured(apply_measurements(program, measurements))
