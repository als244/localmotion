"""Lightweight LocalMotion service and training clients, without engine or models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .config import (
    BatchConfig,
    BuildCandidates,
    BuildCase,
    Execution,
    LoRA,
    Memory,
    Model,
    Objective,
    Operation,
    Optimizer,
    OverlapRates,
    PlanCandidates,
    PlanCase,
    Resources,
    TransferRates,
    Weights,
    WorkerSettings,
)
from .datum import Datum
from .parallelism import Parallelism

if TYPE_CHECKING:
    from .parameters import ParameterInfo as ParameterInfo
    from .parameters import ParameterSummary as ParameterSummary
    from .protocol.setup import TrainingSetup as TrainingSetup
    from .service import ServiceClient as ServiceClient
    from .training import TrainingClient as TrainingClient
    from .transport.ssh import SSH as SSH

__version__ = "0.1.0.dev0"
__all__ = [
    "SSH",
    "BatchConfig",
    "BuildCandidates",
    "BuildCase",
    "Datum",
    "Execution",
    "LoRA",
    "Memory",
    "Model",
    "Objective",
    "Operation",
    "Optimizer",
    "OverlapRates",
    "Parallelism",
    "ParameterInfo",
    "ParameterSummary",
    "PlanCandidates",
    "PlanCase",
    "Resources",
    "ServiceClient",
    "TrainingClient",
    "TrainingSetup",
    "TransferRates",
    "Weights",
    "WorkerSettings",
]


def __getattr__(name: str) -> Any:
    modules = {
        "ParameterInfo": ".parameters",
        "ParameterSummary": ".parameters",
        "ServiceClient": ".service",
        "TrainingClient": ".training",
        "TrainingSetup": ".protocol.setup",
        "SSH": ".transport.ssh",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
