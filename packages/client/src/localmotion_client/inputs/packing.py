"""Deterministic finite-call packing with bounded repair and no extra buffers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from localmotion_client import BatchConfig
from localmotion_client.placement import InputPlacement
from localmotion_client.protocol.inputs import InputSchema

from .rebalance import rebalance_groups
from .shapes import BufferShape, PackingSchedule, packed_paths
from .validation import ValidatedBatch


class PackingError(ValueError):
    """The exact call has no packing found within its prepared bounded family."""


@dataclass(frozen=True)
class PackedAssignment:
    batch: ValidatedBatch
    schedule: PackingSchedule
    records: tuple[tuple[int, ...], ...]
    groups: tuple[tuple[tuple[int, ...], ...], ...]
    strategy: Literal["best_fit", "balanced", "repair", "coverage"]
    repair_nodes: int = 0


def atomic_groups(
    count: int, groups: Sequence[Sequence[int]] | None
) -> tuple[tuple[int, ...], ...]:
    atomic = (
        tuple((i,) for i in range(count))
        if groups is None
        else tuple(tuple(group) for group in groups)
    )
    indices = [i for group in atomic for i in group]
    if (
        any(not group for group in atomic)
        or any(type(i) is not int for i in indices)
        or sorted(indices) != list(range(count))
    ):
        raise ValueError("atomic groups must cover every Datum exactly once")
    return atomic


def pack_batch(
    batch: ValidatedBatch,
    schema: InputSchema,
    limits: BatchConfig,
    placement: InputPlacement,
    schedule: PackingSchedule,
    *,
    groups: Sequence[Sequence[int]] | None = None,
    max_repair_nodes: int = 10000,
) -> PackedAssignment:
    """Pack atomic Datum/groups; never split context or cross a call boundary.

    The declaration author must permit grouping/reordering and masked padding.
    Preparation separately proves collective order and memory admission. A
    bounded heuristic failure is explicit, never an extra buffer.
    """
    batch.require_context(schema, limits)
    if type(max_repair_nodes) is not int or max_repair_nodes < 0:
        raise ValueError("max_repair_nodes must be a nonnegative integer")
    schedule.validate(schema, limits, placement)
    atomic = atomic_groups(len(batch.fields), groups)
    definitions = {tuple(field.path): field for field in schema.fields}
    buffers = schedule.buffers
    paths = buffers[0].fields
    packed = packed_paths(definitions, paths)
    shared = tuple(path for path in paths if definitions[path].batching == "shared")
    for values in batch.fields:
        if paths.keys() - values.keys():
            raise ValueError("physical buffer requires an absent validated input field")
    capacities = [buffer.resources(definitions) for buffer in buffers]
    record_count = len(batch.fields)
    if record_count > sum(buffer.max_datums for buffer in buffers):
        raise PackingError(f"{schedule.name}: too few prepared record slots")
    costs = []
    for group in atomic:
        cost = [len(group)]
        for path in packed:
            axis = definitions[path].pack_axis
            assert axis is not None
            cost.append(sum(batch.fields[i][path].shape[axis] for i in group))
        costs.append(tuple(cost))
    if costs and any(
        sum(required) > sum(available)
        for required, available in zip(
            zip(*costs, strict=True), zip(*capacities, strict=True), strict=True
        )
    ):
        raise PackingError(f"{schedule.name}: total input exceeds the prepared buffers")

    def shapes_fit(group: Sequence[int], physical: BufferShape) -> bool:
        for index in group:
            for path, shape in physical.fields.items():
                field = definitions[path]
                offset = field.batching == "stack"
                for axis, length in enumerate(batch.fields[index][path].shape):
                    if axis != field.pack_axis and (
                        length > shape[axis + offset]
                        or (field.batching == "shared" and length != shape[axis])
                    ):
                        return False
        return True

    # With identical costs and identical buffers, best fit fills each buffer
    # in order. Compute that same assignment directly for any input schema.
    if (
        costs
        and not shared
        and all(cost == costs[0] for cost in costs)
        and all(buffer == buffers[0] for buffer in buffers)
    ):
        per_buffer = min(
            cap // size
            for cap, size in zip(capacities[0], costs[0], strict=True)
            if size
        )
        if per_buffer * len(buffers) < len(atomic) or not shapes_fit(
            range(record_count), buffers[0]
        ):
            raise PackingError(
                f"{schedule.name}: groups do not fit the prepared buffers"
            )
        groups_by_buffer = tuple(
            atomic[i * per_buffer : (i + 1) * per_buffer] for i in range(len(buffers))
        )
        return PackedAssignment(
            batch,
            schedule,
            tuple(
                tuple(i for group in slot for i in group) for slot in groups_by_buffer
            ),
            groups_by_buffer,
            "best_fit",
        )

    compatible = []
    for group in atomic:
        shared_ok = all(
            batch.fields[group[0]][path].equivalent(batch.fields[i][path])
            for path in shared
            for i in group[1:]
        )
        compatible.append(
            [shared_ok and shapes_fit(group, buffer) for buffer in buffers]
        )

    maxima = [max(values) for values in zip(*capacities, strict=True)]
    order = sorted(
        range(len(atomic)),
        key=lambda i: (
            -max(
                (
                    cost / max(cap, 1)
                    for cost, cap in zip(costs[i], maxima, strict=True)
                ),
                default=0,
            ),
            -sum(costs[i]),
            i,
        ),
    )
    used = [[0] * len(maxima) for _ in buffers]
    assigned: list[list[int]] = [[] for _ in buffers]

    def accepts(group: int, index: int, resident: int | None) -> bool:
        return compatible[group][index] and (
            resident is None
            or all(
                batch.fields[atomic[resident][0]][path].equivalent(
                    batch.fields[atomic[group][0]][path]
                )
                for path in shared
            )
        )

    def candidates(group: int, *, balanced: bool = False) -> list[int]:
        result = []
        for index, capacity in enumerate(capacities):
            resident = assigned[index][0] if assigned[index] else None
            if any(
                a + b > cap
                for a, b, cap in zip(used[index], costs[group], capacity, strict=True)
            ) or not accepts(group, index, resident):
                continue
            result.append(index)
        return sorted(
            result,
            key=lambda i: (
                (-1 if balanced else 1)
                * sum(
                    (cap - a - b) / max(cap, 1)
                    for a, b, cap in zip(
                        used[i], costs[group], capacities[i], strict=True
                    )
                ),
                i,
            ),
        )

    def assign(group: int, index: int, sign: int) -> None:
        for axis, size in enumerate(costs[group]):
            used[index][axis] += sign * size
        if sign == 1:
            assigned[index].append(group)
        else:
            assert assigned[index].pop() == group

    strategy: Literal["best_fit", "balanced", "repair"] | None = None
    for balanced in (False, True):
        # Filling one buffer first can exhaust another buffer's record slots
        # before its token capacity. Try spreading the same atomic groups before
        # spending the bounded repair budget; all compatibility checks are shared.
        assigned = [[] for _ in buffers]
        used = [[0] * len(maxima) for _ in buffers]
        for group_index in order:
            choices = candidates(group_index, balanced=balanced)
            if not choices:
                break
            assign(group_index, choices[0], 1)
        else:
            strategy = "balanced" if balanced else "best_fit"
            break
    nodes = 0
    if strategy is None:
        # Both greedy passes can strand a small group in a nearly full batch.
        # Try bounded exchanges before backtracking. On a miss, retain the
        # original search budget and candidate order for previously admitted calls.
        rebalanced, checks = rebalance_groups(
            order, costs, capacities, accepts, max_repair_nodes
        )
        if rebalanced is not None:
            assigned = rebalanced
            strategy = "repair"
            nodes = checks
    if strategy is None:
        assigned = [[] for _ in buffers]
        used = [[0] * len(maxima) for _ in buffers]
        shape_keys = [(b.max_datums, tuple(sorted(b.fields.items()))) for b in buffers]

        def repair(position: int) -> bool:
            nonlocal nodes
            if position == len(order):
                return True
            if nodes >= max_repair_nodes:
                return False
            nodes += 1
            group = order[position]
            empty_shapes = set()
            for index in candidates(group):
                if not assigned[index]:
                    if shape_keys[index] in empty_shapes:
                        continue
                    empty_shapes.add(shape_keys[index])
                assign(group, index, 1)
                if repair(position + 1):
                    return True
                assign(group, index, -1)
            return False

        # Large calls rely on the certified family construction, not unbounded
        # exponential search or Python recursion proportional to token count.
        if len(atomic) > 64 or not repair(0):
            raise PackingError(
                f"{schedule.name}: cannot pack this exact batch into its "
                f"{len(buffers)} prepared buffers (repair nodes {nodes}); "
                "use another explicitly prepared shape or submit explicit "
                "accumulation parts"
            )
        strategy = "repair"
    result_groups = tuple(tuple(atomic[i] for i in group) for group in assigned)
    return PackedAssignment(
        batch,
        schedule,
        tuple(tuple(i for group in groups for i in group) for groups in result_groups),
        result_groups,
        strategy,
        nodes,
    )


def select_schedule(
    batch: ValidatedBatch,
    schema: InputSchema,
    limits: BatchConfig,
    placement: InputPlacement,
    candidates: Sequence[PackingSchedule],
    *,
    groups: Sequence[Sequence[int]] | None = None,
    max_repair_nodes: int = 10000,
) -> PackedAssignment:
    """Try only admitted candidates, in preparation's predicted-cost order."""
    failures = []
    for candidate in candidates:
        try:
            return pack_batch(
                batch,
                schema,
                limits,
                placement,
                candidate,
                groups=groups,
                max_repair_nodes=max_repair_nodes,
            )
        except PackingError as error:
            failures.append(str(error))
    raise PackingError(
        "no prepared schedule covers the submitted batch: " + "; ".join(failures)
    )
