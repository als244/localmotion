"""The one version every LocalMotion artifact carries.

Every serialized structure, in the artifact store or outside it (plans,
programs, schedules, measurements, diagnostics, qualification results, fixtures),
names its schema as ``localmotion.<kind>/v<ARTIFACT_VERSION>``. Field names in
Program digests also identify saved checkpoints and memory layouts. Their wire
spelling must remain stable across Python API changes.
The C library carries the same number as ``LOCALMOTION_ARTIFACT_VERSION`` for
the digests it computes.
"""

from __future__ import annotations

from typing import Final

ARTIFACT_VERSION: Final = 1


# These names are part of the canonical v1 program encoding.
TASK_FORM_KEY: Final = "profile_key"
TASK_COST_ID: Final = "profile_id"
TASK_COSTS: Final = "profiles"
MEASUREMENT_SCENARIO: Final = "profiling_scenario"


def artifact_schema(kind: str) -> str:
    return f"localmotion.{kind}/v{ARTIFACT_VERSION}"


__all__ = ["ARTIFACT_VERSION", "artifact_schema"]
