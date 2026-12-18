"""Bind saved weight/gradient shards to the existing compound transfer path."""

from typing import TYPE_CHECKING

import torch

from localmotion.parallelism import GroupRef

if TYPE_CHECKING:
    from localmotion.artifacts.plan import Plan
    from localmotion.artifacts.program import Program
    from localmotion.communication.binding.groups import GroupBindings


def pipelined_fetches(plan: "Plan") -> frozenset[str]:
    """Read the saved recipe so existing serial plans keep their original streams."""
    return frozenset(
        alias.alias_group_id
        for alias in plan._costed_program.alias_groups
        if alias.transfer is not None and alias.transfer.fetch[-1].pipelined
    )


class ShardedTransfers:
    """Own descriptor references; registered runtime objects retain their own."""

    def __init__(
        self,
        program: "Program",
        groups: "GroupBindings",
        device: int,
        *,
        pipelined: frozenset[str] = frozenset(),
    ):
        self.descriptors: dict[str, int] = {}
        cache: dict[
            tuple[str | None, int, int, torch.dtype | None, str | None, bool], int
        ] = {}
        try:
            shards = {
                **program.bindings.get("weight_shards", {}),
                **program.bindings.get("gradient_shards", {}),
            }
            for alias, description in shards.items():
                # A gradient kept whole has no split group; it is only summed
                # across its copies.
                group_name = (
                    groups.resolve(GroupRef(alias, description["groups"])).group_name
                    if description["groups"]
                    else None
                )
                gradient = alias in program.bindings.get("gradient_shards", {})
                dtype = (
                    getattr(torch, description["dtype"].removeprefix("torch."))
                    if gradient
                    else None
                )
                replicas = description.get("replica_groups", ())
                replica_name = (
                    groups.resolve(GroupRef(alias + ".replicas", replicas)).group_name
                    if replicas
                    else None
                )
                key = (
                    group_name,
                    description["padded_bytes"],
                    description["logical_bytes"],
                    dtype,
                    replica_name,
                    alias in pipelined,
                )
                if key not in cache:
                    cache[key] = int(
                        torch.ops.localmotion._create_sharded_transfer(
                            group_name,
                            device,
                            description["padded_bytes"],
                            dtype,
                            replica_name,
                            description["logical_bytes"],
                            alias in pipelined,
                        )
                    )
                self.descriptors[alias] = cache[key]
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for descriptor in set(self.descriptors.values()):
            torch.ops.localmotion._close_sharded_transfer(descriptor)
        self.descriptors.clear()
