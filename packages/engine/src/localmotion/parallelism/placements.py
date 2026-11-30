"""The logical parameter used by a rank's computation, before storage sharding."""

from localmotion_client.parallelism.placements import (
    Placement,
    Replicated,
    Sharded,
    placement_from_record,
    placement_record,
)

__all__ = [
    "Placement",
    "Replicated",
    "Sharded",
    "placement_from_record",
    "placement_record",
]
