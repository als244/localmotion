"""Lightweight LocalMotion service and training clients, without engine or models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .config import (
    BatchConfig,
    Execution,
    LoRA,
    Memory,
    Model,
    Objective,
    Operation,
    Optimizer,
    Preparation,
    Resources,
    Weights,
    WorkerSettings,
)
from .datum import Datum
from .parallelism import Parallelism

if TYPE_CHECKING:
    from .service import ServiceClient as ServiceClient
    from .training import TrainingClient as TrainingClient
    from .transport.ssh import SSH as SSH

__version__ = "0.1.0.dev0"
__all__ = [
    "SSH",
    "BatchConfig",
    "Datum",
    "Execution",
    "LoRA",
    "Memory",
    "Model",
    "Objective",
    "Operation",
    "Optimizer",
    "Parallelism",
    "Preparation",
    "Resources",
    "ServiceClient",
    "TrainingClient",
    "Weights",
    "WorkerSettings",
]


def __getattr__(name: str) -> Any:
    modules = {
        "ServiceClient": ".service",
        "TrainingClient": ".training",
        "SSH": ".transport.ssh",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
