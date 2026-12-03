"""Select assigned GPUs before reserving any process resources."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from localmotion_client import Parallelism, Resources
from localmotion_client._records import integer
from localmotion_client.protocol.hardware import (
    HardwareDevice,
    HardwareInventory,
    HardwareNode,
    WorkerPlacement,
)

from ..launch.admission import ResourcesUnavailable


class HardwareSelectionError(ValueError):
    """A public placement diagnostic containing no private paths or credentials."""


@dataclass(frozen=True)
class Selection:
    resources: Resources
    workers: tuple[WorkerPlacement, ...]
    worker_resources: tuple[Resources, ...] = ()


def _per_rank_bytes(device_bytes: int | Sequence[int], ranks: int) -> tuple[int, ...]:
    if isinstance(device_bytes, int):
        value = integer(device_bytes, "worker device bytes", minimum=1)
        return (value,) * ranks
    if not isinstance(device_bytes, (tuple, list)) or len(device_bytes) != ranks:
        raise ValueError("per-worker device_bytes must match logical worker count")
    return tuple(
        integer(value, "worker device bytes", minimum=1) for value in device_bytes
    )


def _merge_worker_resource(base: Resources, override: Resources | None) -> Resources:
    if override is None:
        return base
    return Resources(
        pool=override.pool if override.pool is not None else base.pool,
        node=override.node if override.node is not None else base.node,
        gpu_type=override.gpu_type if override.gpu_type is not None else base.gpu_type,
        devices=override.devices,
    )


def _select_explicit_workers(
    inventory: HardwareInventory,
    *,
    ranks: int,
    per_rank_bytes: tuple[int, ...],
    base: Resources,
    worker_resources: Sequence[Resources | None],
    wait: bool,
) -> Selection:
    if base.devices is not None:
        raise HardwareSelectionError(
            "cannot combine top-level resources.devices with per-worker resources"
        )
    if len(worker_resources) != ranks:
        raise HardwareSelectionError(
            "per-worker resources count differs from logical parallelism"
        )
    effective = [_merge_worker_resource(base, item) for item in worker_resources]
    # Collect candidate (node, device) pairs for each rank.
    candidates: list[list[tuple[HardwareNode, HardwareDevice]]] = []
    for rank, req in enumerate(effective):
        nodes = [
            node
            for node in inventory.nodes
            if (req.pool is None or node.pool == req.pool)
            and (req.node is None or node.id == req.node)
        ]
        if not nodes:
            raise HardwareSelectionError(
                f"worker {rank}: requested pool/node has no assigned hardware"
            )
        if req.devices is not None:
            if len(req.devices) != 1:
                raise HardwareSelectionError(
                    f"worker {rank}: per-worker devices must select one GPU"
                )
            device_id = req.devices[0]
            matches = [
                (node, device)
                for node in nodes
                for device in node.devices
                if (
                    device.index == device_id
                    if isinstance(device_id, int)
                    else device.id == device_id
                )
            ]
            if len(matches) != 1:
                raise HardwareSelectionError(
                    f"worker {rank}: selected device is unavailable or ambiguous"
                )
            node, device = matches[0]
            if device.capacity_bytes < per_rank_bytes[rank] or (
                req.gpu_type is not None and device.gpu_type != req.gpu_type
            ):
                raise HardwareSelectionError(
                    f"worker {rank}: selected device cannot satisfy type/budget"
                )
            candidates.append([(node, device)])
        else:
            matched = [
                (node, device)
                for node in nodes
                for device in node.devices
                if device.capacity_bytes >= per_rank_bytes[rank]
                and (req.gpu_type is None or device.gpu_type == req.gpu_type)
            ]
            if not matched:
                raise HardwareSelectionError(
                    f"worker {rank}: no assigned GPU satisfies requested type/budget"
                )
            matched.sort(
                key=lambda row: (
                    not row[1].available,
                    row[1].capacity_bytes,
                    row[0].id,
                    row[1].index,
                )
            )
            candidates.append(matched)

    # Assign exact-device ranks first so automatic ranks do not collide with them.
    chosen: list[tuple[HardwareNode, HardwareDevice] | None] = [None] * ranks
    used: set[tuple[str, str]] = set()
    pool_name: str | None = None
    order = sorted(range(ranks), key=lambda r: (len(candidates[r]), r))
    for rank in order:
        picked = None
        for node, device in candidates[rank]:
            key = (node.id, device.id)
            if key in used:
                continue
            if pool_name is not None and node.pool != pool_name:
                continue
            picked = (node, device)
            break
        if picked is None:
            raise HardwareSelectionError(
                f"worker {rank}: cannot assign a distinct GPU in one compute pool"
            )
        chosen[rank] = picked
        used.add((picked[0].id, picked[1].id))
        pool_name = picked[0].pool

    selected = [item for item in chosen if item is not None]
    assert len(selected) == ranks
    if not wait and any(not device.available for _, device in selected):
        raise ResourcesUnavailable("compatible assigned workers have live owners")
    if len({node.pool for node, _ in selected}) != 1:
        raise HardwareSelectionError("selected devices span different compute pools")
    gpu_types = {device.gpu_type for _, device in selected}
    common_type = next(iter(gpu_types)) if len(gpu_types) == 1 else None
    normalized = Resources(
        pool=selected[0][0].pool,
        gpu_type=common_type,
    )
    resolved_workers = tuple(
        Resources(
            pool=node.pool,
            node=node.id,
            gpu_type=device.gpu_type,
            devices=(device.id,),
        )
        for node, device in selected
    )
    return Selection(
        normalized,
        tuple(
            WorkerPlacement(rank, node.id, device)
            for rank, (node, device) in enumerate(selected)
        ),
        resolved_workers,
    )


def _group_order(
    candidates: list[tuple[HardwareNode, HardwareDevice]],
    ranks: int,
    cooperating_groups: Sequence[Sequence[int]],
    per_rank_bytes: tuple[int, ...],
) -> list[tuple[HardwareNode, HardwareDevice]] | None:
    """Place each cooperating group on one node when possible."""
    by_node: dict[str, list[tuple[HardwareNode, HardwareDevice]]] = {}
    for row in candidates:
        by_node.setdefault(row[0].id, []).append(row)
    for rows in by_node.values():
        rows.sort(key=lambda row: (not row[1].available, row[1].index))
    remaining = {node_id: list(rows) for node_id, rows in by_node.items()}
    assigned: dict[int, tuple[HardwareNode, HardwareDevice]] = {}
    # Assign larger cooperating groups first to pack them onto single nodes cleanly.
    for group in sorted(cooperating_groups, key=lambda g: (-len(g), tuple(g))):
        size = len(group)
        fitting_nodes = [
            node_id for node_id, rows in remaining.items() if len(rows) >= size
        ]
        if fitting_nodes:
            # Prefer a node with the fewest busy GPUs and tightest fit.
            best_node = min(
                fitting_nodes,
                key=lambda nid: (
                    sum(not dev.available for _, dev in remaining[nid][:size]),
                    len(remaining[nid]) - size,
                    nid,
                ),
            )
            picked = remaining[best_node][:size]
            remaining[best_node] = remaining[best_node][size:]
            for rank, row in zip(group, picked, strict=True):
                assigned[rank] = row
        else:
            # Spread across remaining GPUs when no single node holds the group.
            pool = sorted(
                (row for rows in remaining.values() for row in rows),
                key=lambda row: (not row[1].available, row[0].id, row[1].index),
            )
            if len(pool) < size:
                return None
            picked = pool[:size]
            picked_keys = {(n.id, d.id) for n, d in picked}
            for nid in list(remaining):
                remaining[nid] = [
                    row
                    for row in remaining[nid]
                    if (row[0].id, row[1].id) not in picked_keys
                ]
            for rank, row in zip(group, picked, strict=True):
                assigned[rank] = row
    if len(assigned) != ranks:
        return None
    ordered = [assigned[rank] for rank in range(ranks)]
    if any(
        device.capacity_bytes < per_rank_bytes[rank]
        for rank, (_, device) in enumerate(ordered)
    ):
        return None
    return ordered


def select_hardware(
    inventory: HardwareInventory,
    *,
    ranks: int,
    device_bytes: int | Sequence[int],
    resources: Resources | None = None,
    worker_resources: Sequence[Resources | None] | None = None,
    cooperating_groups: Sequence[Sequence[int]] | None = None,
    layout: Parallelism | None = None,
    wait: bool = False,
) -> Selection:
    integer(ranks, "logical workers", minimum=1)
    per_rank_bytes = _per_rank_bytes(device_bytes, ranks)
    max_bytes = max(per_rank_bytes)
    if type(wait) is not bool:
        raise TypeError("resource waiting must be boolean")
    requested = Resources() if resources is None else resources
    partitions = []
    if layout is not None:
        if layout.world_size != ranks:
            raise ValueError("layout world size differs from logical worker count")
        if 1 < layout.ranks_per_replica < ranks:
            width = layout.ranks_per_replica
            partitions.append(
                tuple(tuple(range(i, i + width)) for i in range(0, ranks, width))
            )
        if layout.inputs is not None:
            cooperating_groups = layout.inputs.partitions.groups
    if cooperating_groups and any(len(group) > 1 for group in cooperating_groups):
        partitions.append(cooperating_groups)
    if worker_resources:
        return _select_explicit_workers(
            inventory,
            ranks=ranks,
            per_rank_bytes=per_rank_bytes,
            base=requested,
            worker_resources=worker_resources,
            wait=wait,
        )
    nodes = [
        node
        for node in inventory.nodes
        if (requested.pool is None or node.pool == requested.pool)
        and (requested.node is None or node.id == requested.node)
    ]
    if not nodes:
        raise HardwareSelectionError("requested pool/node has no assigned hardware")
    selected: list[tuple[HardwareNode, HardwareDevice]]
    if requested.devices is not None:
        if len(requested.devices) != ranks:
            raise HardwareSelectionError(
                "selected device count differs from logical parallelism"
            )
        selected = []
        for device_id in requested.devices:
            matches = [
                (node, device)
                for node in nodes
                for device in node.devices
                if (
                    device.index == device_id
                    if isinstance(device_id, int)
                    else device.id == device_id
                )
            ]
            if len(matches) != 1:
                raise HardwareSelectionError(
                    "selected device is unavailable or ambiguous in this allocation"
                )
            selected.append(matches[0])
        if len({(node.id, device.id) for node, device in selected}) != ranks:
            raise HardwareSelectionError(
                "device indexes and IDs select the same GPU twice"
            )
        if any(
            device.capacity_bytes < per_rank_bytes[rank]
            or (
                requested.gpu_type is not None and device.gpu_type != requested.gpu_type
            )
            for rank, (_, device) in enumerate(selected)
        ):
            raise HardwareSelectionError(
                "selected devices cannot satisfy the requested type/budget"
            )
    else:
        groups: dict[
            tuple[str, str, str | None, int], list[tuple[HardwareNode, HardwareDevice]]
        ] = {}
        for node in nodes:
            for device in node.devices:
                if device.capacity_bytes < max_bytes or (
                    requested.gpu_type is not None
                    and device.gpu_type != requested.gpu_type
                ):
                    continue
                # Unknown hardware cannot be assumed equivalent across nodes.
                key = (
                    node.pool,
                    device.gpu_type or node.id,
                    node.driver,
                    device.capacity_bytes,
                )
                groups.setdefault(key, []).append((node, device))
        choices = []
        for candidates in groups.values():
            if len(candidates) < ranks:
                continue
            # Prefer a complete node to avoid introducing cross-node communication
            # when the same GPU class is available together. Consider all nodes
            # as well when no single node supplies enough available GPUs.
            subsets = [candidates] + [
                [row for row in candidates if row[0].id == node.id] for node in nodes
            ]
            if partitions and any(not device.available for _, device in candidates):
                subsets.append([row for row in candidates if row[1].available])
            for subset in subsets:
                if len(subset) >= ranks:
                    for partition in partitions:
                        grouped = _group_order(subset, ranks, partition, per_rank_bytes)
                        if grouped is not None:
                            choices.append(grouped)
                    ordered = sorted(
                        subset,
                        key=lambda row: (not row[1].available, row[0].id, row[1].index),
                    )[:ranks]
                    choices.append(ordered)
        if not choices:
            raise HardwareSelectionError(
                "logical worker count/budget cannot fit equivalent assigned GPUs"
            )

        def _split_groups(
            rows: list[tuple[HardwareNode, HardwareDevice]],
        ) -> tuple[int, ...]:
            return tuple(
                sum(
                    len({rows[rank][0].id for rank in group}) - 1 for group in partition
                )
                for partition in partitions
            )

        selected = min(
            choices,
            key=lambda rows: (
                sum(not device.available for _, device in rows),
                _split_groups(rows),
                len({node.id for node, _ in rows}),
                sum(device.capacity_bytes for _, device in rows),
                tuple((node.id, device.id) for node, device in rows),
            ),
        )
    if not wait and any(not device.available for _, device in selected):
        raise ResourcesUnavailable("compatible assigned workers have live owners")
    if len({node.pool for node, _ in selected}) != 1:
        raise HardwareSelectionError("selected devices span different compute pools")
    # Mixed GPU types are refused, named devices included: every selected
    # device has one type, capacity and driver (an unknown type is its node's).
    classes = {
        (device.gpu_type or node.id, device.capacity_bytes, node.driver)
        for node, device in selected
    }
    if len(classes) != 1:
        raise HardwareSelectionError("mixed GPU types are refused")
    node, device = selected[0]
    normalized = replace(
        requested,
        pool=node.pool,
        gpu_type=device.gpu_type,
        devices=None
        if requested.devices is None
        else tuple(device.id for _, device in selected),
    )
    return Selection(
        normalized,
        tuple(
            WorkerPlacement(rank, node.id, device)
            for rank, (node, device) in enumerate(selected)
        ),
    )
