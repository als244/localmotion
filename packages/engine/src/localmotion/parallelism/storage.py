"""Independent storage choices for weights, gradients and optimizer tensors."""

from localmotion_client.parallelism.storage import (
    Component,
    ParameterStorage,
    StorageMode,
)

__all__ = [
    "Component",
    "ParameterStorage",
    "StorageMode",
]
