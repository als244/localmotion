"""Convert explicit capacities and host costs to the existing simulator IR."""

from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.pool_memory import PoolMemoryMeasurement
from localmotion.communication import CommunicationInfo
from localmotion.communication.memory import communication_overhead
from localmotion.errors import PlanInfeasibleError
from localmotion.ir import LocalMotionProgram
from localmotion.simulator import SimulationConfig

from .transfers import communication_transfers


def simulation_inputs(
    measured: MeasuredProgram,
    budgets: MemoryBudgets,
    communication: CommunicationInfo,
    pool_memory: PoolMemoryMeasurement | None = None,
    reserved_spill_bytes: int = 0,
) -> tuple[LocalMotionProgram, SimulationConfig]:
    if (
        type(reserved_spill_bytes) is not int
        or not 0 <= reserved_spill_bytes <= budgets.spill_bytes
    ):
        raise ValueError(
            "reserved_spill_bytes must be an int from 0 to the spill budget"
        )
    program = measured._costed_ir(communication)
    spec = measured.program.parallelism
    world_size = 1 if spec is None else spec.world_size
    if pool_memory is not None:
        pool_memory.validate_program(
            budgets.spill_bytes,
            world_size,
            gpu=measured.program.setup.get("gpu"),
            spill_kind=communication.metadata.get("spill_kind"),
        )
    if len(program.devices) != 1:
        raise NotImplementedError(
            "offline planning requires one symmetric rank-local program"
        )
    if world_size > 1 and (
        not (
            measured.program.bindings.get("kind") == "forward"
            or (
                measured.program.bindings.get("kind")
                in {"forward_backward", "step", "optim_step"}
                and measured.program.bindings.get("distributed_training_lowered")
                in {"gradients", "step"}
            )
        )
        or "weight_shards" not in measured.program.bindings
    ):
        raise NotImplementedError(
            "distributed training transfer lowering is not implemented"
        )
    if any(
        (alias.shared_residency is not None and alias.mapped_backing is None)
        or alias.transfer is not None
        for alias in program.alias_groups
    ):
        raise NotImplementedError(
            "offline planning supports no shared resources or distributed transfers"
        )
    if communication.topology and sorted(
        rank for group in communication.topology.values() for rank in group
    ) != list(range(world_size)):
        raise ValueError("topology must contain exactly the declared logical ranks")
    communication_bytes, _ = communication_overhead(measured.program, communication)
    fixed_bytes = (
        measured.fixed_device_bytes
        + communication_bytes
        + (0 if pool_memory is None else pool_memory.process_reservation_bytes)
    )
    capacity = (
        budgets.execution_bytes
        if pool_memory is None
        else min(budgets.execution_bytes, pool_memory.physical_limit_bytes)
    )
    usable = capacity - fixed_bytes
    if usable <= 0:
        raise PlanInfeasibleError(
            "fixed device overhead exhausts the total GPU allowance",
            kind="fixed_overhead",
            required_bytes=fixed_bytes,
            capacity_bytes=capacity,
        )

    # Explicit phases charge both search and exact simulation. Copy and
    # collective volumes remain distinct; none of this changes task measurement.
    program = communication_transfers(measured.program, program, communication)
    rates = {}
    for direction in ("fetch", "evict"):
        rate = getattr(communication, f"{direction}_bytes_per_second")
        concurrent = getattr(communication, f"{direction}_concurrent_bytes_per_second")
        rates[f"{direction}_solo_bandwidth_bytes_per_second"] = round(rate)
        rates[f"{direction}_concurrent_bandwidth_bytes_per_second"] = round(
            rate if concurrent is None else concurrent
        )
    return program, SimulationConfig.single_device(
        program.devices[0].device_id,
        device_capacity_bytes=usable,
        spill_capacity_bytes=budgets.spill_bytes - reserved_spill_bytes,
        **rates,
    )
