"""Offline planning over exported service measurements, without a GPU."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from localmotion.training.preparation.capture.templates import (
        TemplateUse as TemplateUse,
    )
    from localmotion.training.preparation.offline.inputs import (
        PlanningInputs as PlanningInputs,
    )
    from localmotion.training.preparation.offline.plans import (
        LocalPlans as LocalPlans,
    )
    from localmotion.training.preparation.offline.sweep import (
        PlanningSweep as PlanningSweep,
    )
    from localmotion.training.preparation.offline.sweep import (
        SweepRow as SweepRow,
    )
    from localmotion.training.preparation.planning.requests import (
        PlanningRequest as PlanningRequest,
    )

__all__ = [
    "LocalPlans",
    "PlanningInputs",
    "PlanningRequest",
    "PlanningSweep",
    "SweepRow",
    "TemplateUse",
]

_MODULES = {
    "LocalPlans": "localmotion.training.preparation.offline.plans",
    "PlanningInputs": "localmotion.training.preparation.offline.inputs",
    "PlanningRequest": "localmotion.training.preparation.planning.requests",
    "PlanningSweep": "localmotion.training.preparation.offline.sweep",
    "SweepRow": "localmotion.training.preparation.offline.sweep",
    "TemplateUse": "localmotion.training.preparation.capture.templates",
}


def __getattr__(name: str) -> Any:
    target = _MODULES.get(name)
    if target is None:
        raise AttributeError(name)
    value = getattr(import_module(target), name)
    globals()[name] = value
    return value
