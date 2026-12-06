"""Attach saved task identity to preparation failures without hiding their cause."""

from localmotion.artifacts.program import Program
from localmotion.artifacts.task_names import measurement_labels
from localmotion.errors import TaskPhaseError


def task_error(
    error_type: type[TaskPhaseError],
    program: Program,
    key: str,
    phase: str,
    cause: Exception,
) -> TaskPhaseError:
    metadata = program.bindings.get("task_metadata", {}).get(key, {})
    label = measurement_labels(program).get(key, key)
    return error_type(
        f"{phase} failed for {label} ({key}): {cause}",
        structural_contract=metadata.get("structural_contract", key),
        task_kind=metadata.get("kind"),
        operators=tuple(metadata.get("operators", ())),
    )
