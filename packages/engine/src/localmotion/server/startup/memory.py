"""Size a run's automatic memory budgets from the hardware its workers use."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from localmotion_client.config import Memory
from localmotion_client.protocol.hardware import HardwareInventory, WorkerPlacement
from localmotion_client.protocol.training import ResolvedTraining, ResolvedWorker

#: Part of a worker's share of a memory that an automatic budget takes.
AUTOMATIC_SHARE = 0.9


def automatic(memory: Memory) -> bool:
    """Whether either budget is automatic (zero)."""
    return memory.device_gib == 0 or memory.spill_gib == 0


def device_request_bytes(memory: Memory) -> int:
    """Device memory, in bytes, a worker's GPU must have; any for automatic."""
    return 1 if memory.device_gib == 0 else int(memory.device_gib * (1 << 30))


def worker_device_request_bytes(
    config: ResolvedTraining, ranks: int
) -> tuple[int, ...]:
    """Per-rank device memory requirements in bytes."""
    return tuple(
        device_request_bytes(config.worker_memory(rank)) for rank in range(ranks)
    )


def resolve_worker_memories(
    config: ResolvedTraining,
    workers: Sequence[WorkerPlacement],
    inventory: HardwareInventory,
    reserved_host_bytes: Mapping[str, int] | None = None,
) -> tuple[Memory, tuple[ResolvedWorker, ...]]:
    """Size automatic budgets for shared memory and any per-worker overrides.

    When ``config.workers`` is set, each worker with an automatic budget is
    sized from its own assigned GPU and node rather than the global minimum.
    """
    shared = resolve_memory(config.memory, workers, inventory, reserved_host_bytes)
    if not config.workers:
        return shared, ()
    if len(config.workers) != len(workers):
        raise ValueError("resolved workers count must match selected hardware")
    resolved = tuple(
        replace(
            worker_cfg,
            memory=resolve_memory(
                worker_cfg.memory, (placement,), inventory, reserved_host_bytes
            ),
        )
        for worker_cfg, placement in zip(config.workers, workers, strict=True)
    )
    return shared, resolved


def resolve_memory(
    memory: Memory,
    workers: Sequence[WorkerPlacement],
    inventory: HardwareInventory,
    reserved_host_bytes: Mapping[str, int] | None = None,
) -> Memory:
    """Replace each automatic budget with its size on the selected workers.

    A worker's device share is its GPU's memory; its spill share is its node's
    host memory, less what ``reserved_host_bytes`` holds there for the run
    beside the spill pools (by node ID), divided evenly among the node's GPUs.
    One budget applies to every worker, so each automatic budget takes the
    smallest worker's share.
    """
    if not automatic(memory):
        return memory
    if not workers:
        raise ValueError("automatic memory budgets require selected workers")
    nodes = {node.id: node for node in inventory.nodes}
    device = memory.device_gib or _share(
        min(worker.device.capacity_bytes for worker in workers), "device"
    )
    spill = memory.spill_gib or _share(
        min(
            max(
                0,
                nodes[worker.node].host_capacity_bytes
                - (reserved_host_bytes or {}).get(worker.node, 0),
            )
            // len(nodes[worker.node].devices)
            for worker in workers
        ),
        "spill",
    )
    return Memory(device_gib=device, spill_gib=spill)


def _share(capacity_bytes: int, name: str) -> float:
    # Whole MiB, so the size reads back exactly in GiB.
    mebibytes = int(capacity_bytes * AUTOMATIC_SHARE) >> 20
    if mebibytes < 1:
        raise ValueError(f"the selected workers have no memory for a {name} budget")
    return mebibytes / 1024
