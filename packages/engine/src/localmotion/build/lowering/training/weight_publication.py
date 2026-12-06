"""Gather updated compute-weight slices into the ranges their holders need."""

from typing import Any

from localmotion.communication.requests import weight_gather_dtype
from localmotion.ir import ObjectRole, Persistence
from localmotion.parallelism.ownership import ParameterOwnership
from localmotion.schema import TASK_FORM_KEY

from ..catalog import CompiledTasks
from ..collectives import declare_collective
from ..objects import ObjectCatalog


def _holder_exchanges(parameter: ParameterOwnership) -> tuple[tuple[int, ...], ...]:
    """Find equal, contiguous optimizer slices that build each stored weight slice.

    In an ordered 0,2,1,3 optimizer group with weight groups (0,1) and
    (2,3), the first two owners produce weight shard zero and the last two
    produce shard one. Other layouts can always reconstruct the full weight
    within the optimizer group before retaining the specified storage slice.
    """
    owners = parameter.optimizer.groups
    holders = parameter.compute_weights.groups
    num_shards = len(holders[0])
    width, remainder = divmod(len(owners[0]), num_shards)
    if remainder or width <= 1 or num_shards == 1:
        return ()
    shard_by_rank = {rank: i for group in holders for i, rank in enumerate(group)}
    exchanges = []
    for members in owners:
        for index in range(num_shards):
            group = members[index * width : (index + 1) * width]
            if any(shard_by_rank[rank] != index for rank in group):
                return ()
            exchanges.append(group)
    return tuple(exchanges)


def publish_compute_weight(
    parameter: ParameterOwnership,
    model_id: str,
    dtype: str,
    shard_elements: int,
    element_bytes: int,
    catalog: ObjectCatalog,
    compiled: CompiledTasks,
    collectives: dict[str, Any],
    views: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Bind an ordered chain of in-place publications in the model allocation."""
    alias = catalog.alias_id(model_id)
    owners = parameter.optimizer.groups
    padded = shard_elements * element_bytes * len(owners[0])
    catalog.pad_alias(alias, padded)

    def view(elements: int, groups: tuple[tuple[int, ...], ...] = ()) -> str:
        obj = catalog.add_output_view(
            alias_id=alias,
            offset_bytes=0,
            span_bytes=elements * element_bytes,
            role=ObjectRole.PARAMETER,
            persistence=Persistence.CHECKPOINT,
        )
        if groups:
            views[obj] = {
                "groups": groups,
                "elements": elements,
                "dtype": dtype,
                "parameter_name": parameter.name,
            }
        return obj

    owned = view(shard_elements, owners)
    source = owned
    publications = []
    holders = _holder_exchanges(parameter)
    steps = (holders, parameter.compute_weights.groups) if holders else (owners,)
    for index, groups in enumerate(steps):
        shard_elements *= len(groups[0])
        partial = index + 1 < len(steps)
        target = view(
            shard_elements, parameter.compute_weights.groups if partial else ()
        )
        key = declare_collective(
            {
                "operation": "all_gather",
                "groups": groups,
                "tensor_bytes": shard_elements * element_bytes,
                "dtype": weight_gather_dtype(dtype),
                "inplace": True,
            },
            compiled,
            collectives,
        )
        publications.append(
            {
                TASK_FORM_KEY: key,
                "source": source,
                "destination": target,
                **({"holder_exchange": True} if partial else {}),
            }
        )
        source = target
    return owned, publications
