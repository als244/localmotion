"""Canonical compiled-reference storage for numerical qualification."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from localmotion.schema import artifact_schema
from localmotion_workloads.models.expert_names import current_name

from .kernel_selection import selection_path

if TYPE_CHECKING:
    import torch

    from .request import CaseRequest

REFERENCE_SCHEMA = artifact_schema("compiled_reference")
DEFAULT_REFERENCE_DIRECTORY = Path("qualification/reference/numerical/approximately_1b")


def canonical_reference_path(
    root: Path,
    *,
    model_name: str,
    implementation: str,
) -> Path:
    """Return the single identity-checked reference slot for one provider cell."""

    return root.expanduser().resolve() / model_name / implementation / "reference.pt"


def reference_model_state(
    case: CaseRequest, state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Resolve historical parameter names in a built-in model's reference."""
    if case.case_factory is not None:
        return state
    result = {}
    for name, tensor in state.items():
        current = current_name(case.family, name)
        if current in result:
            raise ValueError(f"compiled reference contains two entries for {current!r}")
        result[current] = tensor
    return result


def reference_inputs_path(reference: Path) -> Path:
    """Return the exact-input sidecar belonging to one reference state."""

    return reference.with_name("inputs.pt")


def reference_artifact_exists(reference: Path) -> bool:
    """Return whether state, exact inputs and frozen kernel selection exist."""

    return (
        reference.is_file()
        and reference_inputs_path(reference).is_file()
        and selection_path(reference).is_file()
    )


__all__ = [
    "DEFAULT_REFERENCE_DIRECTORY",
    "REFERENCE_SCHEMA",
    "canonical_reference_path",
    "reference_artifact_exists",
    "reference_inputs_path",
    "reference_model_state",
]
