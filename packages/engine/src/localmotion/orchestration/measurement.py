"""Resolve one serializable measurement policy for phase workers."""

from collections.abc import Mapping
from typing import Any

from localmotion import MeasurementOptions
from localmotion.task.measurement_options import resolve_options


def measurement_options(config: Mapping[str, Any]) -> MeasurementOptions:
    """Accept a Python policy or partial JSON object; reject conflicting shortcuts."""
    policy = config.get("measurement")
    if isinstance(policy, Mapping):
        policy = MeasurementOptions(**policy)
    return resolve_options(
        policy, config.get("warmup_seconds"), config.get("measure_seconds")
    )
