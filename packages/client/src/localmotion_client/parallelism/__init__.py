"""Parallelism declarations and built-in sharding helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ..placement.groups import GroupRef
from ..placement.inputs import (
    InputFieldPlacement,
    InputPlacement,
    OutputPlacement,
)
from .placements import (
    Placement,
    Replicated,
    Sharded,
    placement_from_record,
    placement_record,
)
from .spec import MIN_SHARD_BYTES, Parallelism
from .storage import Component, ParameterStorage, StorageMode

__all__ = [
    "MIN_SHARD_BYTES",
    "Component",
    "GroupRef",
    "InputFieldPlacement",
    "InputPlacement",
    "OutputPlacement",
    "Parallelism",
    "ParameterStorage",
    "Placement",
    "Replicated",
    "Sharded",
    "StorageMode",
    "context_parallel",
    "data_parallel",
    "expert_parallel",
    "placement_from_record",
    "placement_record",
]


def _parse_outputs(
    outputs: Mapping[str, OutputPlacement | Mapping[str, Any]] | None,
) -> dict[str, OutputPlacement]:
    if not outputs:
        return {}
    parsed: dict[str, OutputPlacement] = {}
    for name, value in outputs.items():
        if isinstance(value, OutputPlacement):
            parsed[name] = value
        elif isinstance(value, Mapping):
            parsed[name] = OutputPlacement(
                mode=value.get("mode", "leader"),
                axis=value.get("axis"),
            )
        else:
            raise TypeError(
                f"output placement for {name!r} must be OutputPlacement or mapping"
            )
    return parsed


def _data_inputs(
    ranks: int,
    *,
    fields: Sequence[Sequence[str]] | None,
    outputs: Mapping[str, OutputPlacement | Mapping[str, Any]] | None,
) -> InputPlacement:
    return InputPlacement(
        partitions=GroupRef("inputs", tuple((r,) for r in range(ranks))),
        fields=tuple(
            InputFieldPlacement(tuple(path), mode="replicate")
            for path in (() if fields is None else fields)
        ),
        loss="leader",
        outputs=_parse_outputs(outputs),
    )


def context_parallel(base: Parallelism, *, size: int) -> Parallelism:
    """Share each logical packed microbatch among consecutive workers.

    The world size, parameter storage, expert ownership and replica reductions
    come from ``base``. Each group shares the complete microbatch token
    capacity. The workload resolves field slices and output assembly once
    the input schema is available. Submit complete documents in their
    original order.

    Parameters
    ----------
    base : Parallelism
        A layout such as `data_parallel` or `expert_parallel` with the default
        input placement. Leave field and output overrides unset.
    size : int
        Workers per context group. Must be a positive divisor of the
        number of ranks in each replica. One leaves the layout unchanged.
        The packed text workload also checks the microbatch capacity and
        head counts during preparation.

    Returns
    -------
    Parallelism
        A Build layout with one independent input partition per group.

    Raises
    ------
    TypeError
        If ``base`` is not a parallelism declaration.
    ValueError
        If the size is invalid or a multi-worker group conflicts with
        existing input placement or the group name ``context``.

    Examples
    --------
    >>> layout = context_parallel(data_parallel(8), size=4)
    >>> layout.group("context").groups
    ((0, 1, 2, 3), (4, 5, 6, 7))
    """
    if not isinstance(base, Parallelism):
        raise TypeError("base must be a Parallelism declaration")
    width = base.ranks_per_replica
    if type(size) is not int or size < 1 or width % size:
        raise ValueError("context size must be a positive divisor of ranks_per_replica")
    if size == 1:
        return base
    if base.inputs is not None and base.inputs != InputPlacement.independent(
        base.world_size
    ):
        raise ValueError("context parallelism requires an unmodified input layout")
    if "context" in base.groups:
        raise ValueError("group name 'context' is already in use")
    groups = tuple(tuple(range(i, i + size)) for i in range(0, width, size))
    layout = replace(base, groups={**base.groups, "context": groups})
    return replace(
        layout,
        inputs=InputPlacement(
            layout.group("context"), loss="partitioned", context_parallel=True
        ),
    )


def data_parallel(
    ranks: int,
    *,
    ranks_per_replica: int | None = None,
    fields: Sequence[Sequence[str]] | None = None,
    outputs: Mapping[str, OutputPlacement | Mapping[str, Any]] | None = None,
    min_shard_bytes: int = MIN_SHARD_BYTES,
) -> Parallelism:
    """Declare data parallelism over ``ranks`` workers.

    Each worker trains on its own part of every batch. Weights, gradients and
    optimizer state are sharded within each replica, except parameters whose
    weight storage is under ``min_shard_bytes``, which every worker keeps whole.

    Parameters
    ----------
    ranks : int
        Total workers and independent input partitions.
    ranks_per_replica : int, optional
        Workers storing one complete copy of the model state. Defaults to
        all workers. Must divide ``ranks``. Matching shards across replicas
        synchronize their gradients before updating.
    fields : sequence of sequence of str, optional
        Input fields each worker receives, each as a path of keys such as
        ``("inputs", "tokens")``. By default they come from the model and
        objective during setup; custom components may list them.
    outputs : mapping of str to OutputPlacement or mapping, optional
        How each named output is assembled across workers, for example
        ``{"prediction": OutputPlacement("leader")}``. None by default.
    min_shard_bytes : int, default MIN_SHARD_BYTES
        Weight storage size, in bytes, below which a parameter is kept whole
        on every worker. Zero shards every parameter.

    Returns
    -------
    Parallelism
        The parallelism declaration, passed as a run's ``parallelism`` setting.
    """
    if type(ranks) is not int or ranks < 1:
        raise ValueError("ranks must be a positive integer")
    width = ranks if ranks_per_replica is None else ranks_per_replica
    if type(width) is not int or width < 1 or ranks % width:
        raise ValueError("ranks_per_replica must be a positive integer dividing ranks")
    return Parallelism.dp(
        ranks_per_replica=width,
        num_replicas=ranks // width,
        min_shard_bytes=min_shard_bytes,
        inputs=_data_inputs(ranks, fields=fields, outputs=outputs),
    )


def expert_parallel(
    ranks: int,
    *,
    fields: Sequence[Sequence[str]] | None = None,
    experts: Sequence[str],
    ranks_per_expert_group: int | None = None,
    outputs: Mapping[str, OutputPlacement | Mapping[str, Any]] | None = None,
    min_shard_bytes: int = MIN_SHARD_BYTES,
) -> Parallelism:
    """Declare expert parallelism over ``ranks`` workers.

    Each worker trains on its own part of every batch and stores its own
    share of the experts. Every other parameter keeps its weights and
    gradients whole on every worker and shards its optimizer state, unless its
    weight storage is under ``min_shard_bytes``.

    Parameters
    ----------
    ranks : int
        Number of workers.
    fields : sequence of sequence of str, optional
        Input fields each worker receives, as in `data_parallel`.
    experts : sequence of str
        Name patterns of parameters to split along their expert axis.
        For default routed LoRA, select the two base banks, ``lora_gate_up_b``
        and ``lora_down_a``. Keep the shared gate/up A and down B replicated.
    ranks_per_expert_group : int, optional
        Ranks that split the expert bank and exchange tokens. Defaults to all
        ranks. With multiple groups, corresponding ranks retain the same
        compute experts and shard their gradient and optimizer state.
    outputs : mapping of str to OutputPlacement or mapping, optional
        How each named output is assembled across workers, as in
        `data_parallel`.
    min_shard_bytes : int, default MIN_SHARD_BYTES
        Weight storage size, in bytes, below which a non-expert parameter
        keeps its optimizer state whole on every worker. Zero shards every
        one. Expert parameters stay split whatever their size.

    Returns
    -------
    Parallelism
        The parallelism declaration, passed as a run's ``parallelism`` setting.
    """
    width = ranks if ranks_per_expert_group is None else ranks_per_expert_group
    if (
        type(ranks) is not int
        or ranks <= 0
        or type(width) is not int
        or width <= 0
        or ranks % width
    ):
        raise ValueError("ranks_per_expert_group must be a positive divisor of ranks")
    groups = {
        "all_ranks": (tuple(range(ranks)),),
        "local": tuple((r,) for r in range(ranks)),
    }
    expert_group = "all_ranks"
    expert_storage = ParameterStorage(group="local")
    if width < ranks:
        expert_group = "experts"
        groups["experts"] = tuple(
            tuple(range(start, start + width)) for start in range(0, ranks, width)
        )
        groups["expert_copies"] = tuple(
            tuple(range(index, ranks, width)) for index in range(width)
        )
        expert_storage = ParameterStorage(
            group="expert_copies",
            compute_weights="replicated",
            gradients="sharded",
            optimizer="sharded",
            min_shard_bytes=0,
        )
    return Parallelism(
        ranks_per_replica=ranks,
        num_replicas=1,
        groups=groups,
        default_parameter_placement=Replicated(),
        parameter_placements={name: Sharded(expert_group, 0) for name in experts},
        default_parameter_storage=ParameterStorage(
            group="all_ranks",
            compute_weights="replicated",
            gradients="replicated",
            optimizer="sharded",
            min_shard_bytes=min_shard_bytes,
        ),
        parameter_storage={name: expert_storage for name in experts},
        inputs=_data_inputs(ranks, fields=fields, outputs=outputs),
    )
