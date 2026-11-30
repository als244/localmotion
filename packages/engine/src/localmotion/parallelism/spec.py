"""One complete-model replica, repeated without changing its sharding factor."""

from localmotion_client.parallelism.spec import MIN_SHARD_BYTES, Parallelism

__all__ = [
    "MIN_SHARD_BYTES",
    "Parallelism",
]
