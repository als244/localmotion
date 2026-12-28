"""Allocation service records and transport boundaries."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from localmotion.orchestration.capture.files import (
        CollectorLimits as CollectorLimits,
    )
    from localmotion.orchestration.nodes.authentication import (
        NodeAccess as NodeAccess,
    )
    from localmotion.orchestration.nodes.authentication import (
        NodeTokens as NodeTokens,
    )
    from localmotion.orchestration.nodes.daemon import NodeDaemon as NodeDaemon
    from localmotion.training.worker.protocol import WorkerScope as WorkerScope
    from localmotion.training.worker.protocol import WorkerStartup as WorkerStartup
    from localmotion.training.worker.resources import WorkerHost as WorkerHost

    from .allocation import Allocation as Allocation
    from .authentication import BearerTokens as BearerTokens
    from .deployment import ServerLimits as ServerLimits
    from .local import local_client as local_client
    from .service import Server as Server
    from .startup.configuration import LocalCreationLimits as LocalCreationLimits

__all__ = [
    "Allocation",
    "BearerTokens",
    "CollectorLimits",
    "LocalCreationLimits",
    "NodeAccess",
    "NodeDaemon",
    "NodeTokens",
    "Server",
    "ServerLimits",
    "WorkerHost",
    "WorkerScope",
    "WorkerStartup",
    "local_client",
]

_MODULES = {
    "local_client": ".local",
    "Allocation": ".allocation",
    "BearerTokens": ".authentication",
    "CollectorLimits": "localmotion.orchestration.capture.files",
    "LocalCreationLimits": ".startup.configuration",
    "NodeAccess": "localmotion.orchestration.nodes.authentication",
    "NodeDaemon": "localmotion.orchestration.nodes.daemon",
    "NodeTokens": "localmotion.orchestration.nodes.authentication",
    "Server": ".service",
    "ServerLimits": ".deployment",
    "WorkerHost": "localmotion.training.worker.resources",
    "WorkerScope": "localmotion.training.worker.protocol",
    "WorkerStartup": "localmotion.training.worker.protocol",
}


def __getattr__(name: str) -> Any:
    target = _MODULES.get(name)
    if target is None:
        raise AttributeError(name)
    module = (
        import_module(target, __name__)
        if target.startswith(".")
        else import_module(target)
    )
    value = getattr(module, name)
    globals()[name] = value
    return value
