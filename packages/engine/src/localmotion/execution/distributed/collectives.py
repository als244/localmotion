"""Resolve a saved collective task against the worker's ordered groups."""

from collections.abc import Mapping
from typing import Any

from localmotion.communication.binding.groups import GroupBindings
from localmotion.communication.requests import CollectiveRequest
from localmotion.communication.task import PackedCollective
from localmotion.parallelism import GroupRef


class CollectiveTask(PackedCollective):
    def __init__(self, description: Mapping[str, Any], groups: GroupBindings):
        reference = GroupRef("collective", description["groups"])
        super().__init__(
            CollectiveRequest(
                description["operation"],
                reference.members(groups.logical_rank),
                description["tensor_bytes"],
                description["dtype"],
                inplace=description.get("inplace"),
            ),
            groups.resolve(reference),
        )
