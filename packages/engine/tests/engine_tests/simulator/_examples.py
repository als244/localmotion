"""Programs that isolate simulator timing and capacity behavior."""

from __future__ import annotations

from localmotion.ir import (
    AliasGroupSpec,
    DeviceSpec,
    LocalMotionProgram,
    MemoryAction,
    MemoryActionKind,
    MemoryLocation,
    MemorySchedule,
    ObjectRole,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskCost,
    TaskSpec,
)
from localmotion.simulator import SimulationConfig


def calibrated_config(
    *,
    device_capacity_bytes: int = 1024,
    spill_capacity_bytes: int = 1024,
) -> SimulationConfig:
    return SimulationConfig.single_device(
        "cuda_0",
        device_capacity_bytes=device_capacity_bytes,
        spill_capacity_bytes=spill_capacity_bytes,
        fetch_solo_bandwidth_bytes_per_second=1_000_000_000,
        fetch_concurrent_bandwidth_bytes_per_second=(1_000_000_000),
        evict_solo_bandwidth_bytes_per_second=1_000_000_000,
        evict_concurrent_bandwidth_bytes_per_second=(1_000_000_000),
    )


def overlap_program() -> LocalMotionProgram:
    compute = ResourceSpec("cuda_0", ResourceKind.COMPUTE)
    return LocalMotionProgram(
        devices=(DeviceSpec("cuda_0"),),
        alias_groups=(
            AliasGroupSpec("input_storage", "cuda_0", 64),
            AliasGroupSpec("activation_storage", "cuda_0", 128),
            AliasGroupSpec("output_storage", "cuda_0", 64),
        ),
        objects=(
            ObjectSpec("input", "input_storage", 0, 64, ObjectRole.INPUT),
            ObjectSpec(
                "activation",
                "activation_storage",
                0,
                128,
                ObjectRole.ACTIVATION,
            ),
            ObjectSpec("output", "output_storage", 0, 64, ObjectRole.OUTPUT),
        ),
        measurements=(
            TaskCost("produce_measurement", 100, 16, "produce_abi"),
            TaskCost("middle_measurement", 400, 8, "middle_abi"),
            TaskCost("spacer_measurement", 300, 8, "spacer_abi"),
            TaskCost("consume_measurement", 100, 16, "consume_abi"),
        ),
        tasks=(
            TaskSpec(
                "produce",
                compute,
                "produce_measurement",
                inputs=("input",),
                outputs=("activation",),
            ),
            TaskSpec(
                "middle",
                compute,
                "middle_measurement",
                dependencies=("produce",),
                inputs=("input",),
            ),
            TaskSpec(
                "spacer",
                compute,
                "spacer_measurement",
                dependencies=("middle",),
                inputs=("input",),
            ),
            TaskSpec(
                "consume",
                compute,
                "consume_measurement",
                dependencies=("produce", "spacer"),
                inputs=("activation",),
                outputs=("output",),
            ),
        ),
    )


def overlap_schedule() -> MemorySchedule:
    return MemorySchedule(
        initial_residency=(ResidencySpec("input_storage", MemoryLocation.DEVICE),),
        actions=(
            MemoryAction(
                "produce",
                "activation_storage",
                MemoryActionKind.EVICT,
            ),
            MemoryAction(
                "middle",
                "activation_storage",
                MemoryActionKind.FETCH,
            ),
            MemoryAction(
                "consume",
                "activation_storage",
                MemoryActionKind.RELEASE,
            ),
        ),
        final_residency=(ResidencySpec("output_storage", MemoryLocation.DEVICE),),
    )


def concurrent_lane_program() -> LocalMotionProgram:
    compute = ResourceSpec("cuda_0", ResourceKind.COMPUTE)
    communication = ResourceSpec("cuda_0", ResourceKind.COMMUNICATION)
    return LocalMotionProgram(
        devices=(DeviceSpec("cuda_0"),),
        alias_groups=(AliasGroupSpec("input_storage", "cuda_0", 64),),
        objects=(ObjectSpec("input", "input_storage", 0, 64, ObjectRole.INPUT),),
        measurements=(
            TaskCost("compute_measurement", 100, 8, "compute_abi"),
            TaskCost("communication_measurement", 200, 4, "communication_abi"),
        ),
        tasks=(
            TaskSpec(
                "compute",
                compute,
                "compute_measurement",
                inputs=("input",),
            ),
            TaskSpec(
                "communication",
                communication,
                "communication_measurement",
                inputs=("input",),
            ),
        ),
    )


def initial_only_schedule() -> MemorySchedule:
    return MemorySchedule(
        initial_residency=(ResidencySpec("input_storage", MemoryLocation.DEVICE),),
        actions=(),
    )


def ordered_action_program() -> LocalMotionProgram:
    compute = ResourceSpec("cuda_0", ResourceKind.COMPUTE)
    communication = ResourceSpec("cuda_0", ResourceKind.COMMUNICATION)
    return LocalMotionProgram(
        devices=(DeviceSpec("cuda_0"),),
        alias_groups=(
            AliasGroupSpec("long_storage", "cuda_0", 64),
            AliasGroupSpec("short_storage", "cuda_0", 32),
        ),
        objects=(
            ObjectSpec("long_output", "long_storage", 0, 64),
            ObjectSpec("short_output", "short_storage", 0, 32),
        ),
        measurements=(
            TaskCost("long_measurement", 200, 0, "long_abi"),
            TaskCost("short_measurement", 10, 0, "short_abi"),
        ),
        tasks=(
            TaskSpec(
                "long_task",
                compute,
                "long_measurement",
                outputs=("long_output",),
            ),
            TaskSpec(
                "short_task",
                communication,
                "short_measurement",
                outputs=("short_output",),
            ),
        ),
    )


def ordered_action_schedule() -> MemorySchedule:
    return MemorySchedule(
        initial_residency=(),
        actions=(
            MemoryAction("long_task", "long_storage", MemoryActionKind.EVICT),
            MemoryAction("short_task", "short_storage", MemoryActionKind.EVICT),
        ),
        final_residency=(
            ResidencySpec("long_storage", MemoryLocation.SPILL),
            ResidencySpec("short_storage", MemoryLocation.SPILL),
        ),
    )
