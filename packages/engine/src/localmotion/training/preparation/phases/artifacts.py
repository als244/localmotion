"""Resume exact phase artifacts and classify only existing recoverable failures."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.program import Program
from localmotion.communication.info import CommunicationInfo
from localmotion.orchestration.launch.workers import Workers
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
    validate_allocation_coverage,
)
from localmotion.training.preparation.capture.failures import (
    PreparationFailure,
    prune_failed_templates,
)
from localmotion.training.preparation.capture.target import check_target
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    validate_template,
)
from localmotion.training.preparation.planning.identity import validate_measurement
from localmotion.training.preparation.planning.records import PlanRejection


def attempt(
    root: Path,
    key: str,
    phase: Literal["build", "measure"],
    operation: Callable[[], None],
    group: Workers,
) -> bool:
    """A collective failure aborts its workers; only independent OOMs are pruned."""
    if group.count > 1:
        operation()
        return True
    from localmotion.orchestration.candidates import attempt as try_candidate

    entry: dict[str, Any] = {"name": key}
    try_candidate(entry, phase, operation, device=0)
    if "failure" in entry:
        PreparationFailure(key, phase, entry["failure"]["message"]).save(
            root / "failures" / f"{key}.lm"
        )
    else:
        (root / "failures" / f"{key}.lm").unlink(missing_ok=True)
    return "failure" not in entry


def reused[T](path: Path, group: Workers, load: Callable[[], T]) -> T | None:
    """All participants take the same branch and report validation failures."""
    if not all(group.gather(path.is_file())):
        return None
    result, error = None, None
    try:
        result = load()
    except Exception as failure:
        error = str(failure)
    errors = [message for message in group.gather(error) if message is not None]
    if errors:
        raise ValueError(
            f"cannot reuse saved phase artifact {path}: {'; '.join(errors)}"
        )
    print(f"reusing {path}", flush=True)
    return result


def program_at(root: Path, inventory: TemplateInventory, key: str) -> Program:
    program = Program.load(root / "programs" / f"{key}.lm")
    template = inventory.templates[key]
    validate_template(template, program)
    validate_allocation_coverage(template, program)
    target = check_target(program, for_finalization=True)
    if target is program:
        return program
    # Coverage binds the complete Program, including its GPU model. Verify the
    # producer's original proof above before deriving one for the private copy.
    return replace(
        target,
        bindings={
            **target.bindings,
            "allocation_coverage": allocation_coverage(template, target),
        },
    )


def measurement_at(
    root: Path, inventory: TemplateInventory, key: str
) -> MeasuredProgram:
    measured = MeasuredProgram.load(root / "measured" / f"{key}.lm")
    validate_measurement(inventory, key, measured)
    check_target(measured.program)
    source = program_at(root, inventory, key)
    if measured.program.digest != source.digest:
        raise ValueError("saved measurement belongs to another source capture")
    return measured


def calibration_at(root: Path, inventory: TemplateInventory, key: str) -> bool:
    """Retained overlap/communication must preserve the original memory evidence."""
    source = measurement_at(root, inventory, key)
    calibrated = MeasuredProgram.load(root / "calibrated" / f"{key}.lm")
    communication = CommunicationInfo.load(root / "communication" / f"{key}.lm")
    validate_measurement(inventory, key, calibrated)
    if (
        calibrated.program.digest != source.program.digest
        or calibrated.fixed_device_bytes != source.fixed_device_bytes
        or communication.metadata.get(
            "measurement_options", communication.metadata.get("profiling_options")
        )
        != inventory.layouts.setup.config.preparation.measurement.to_dict()
    ):
        raise ValueError("saved calibration differs from its measured capture/policy")
    for key, original in source.task_measurements.items():
        actual = calibrated.task_measurements[key]
        if any(
            getattr(actual, field) != getattr(original, field)
            for field in (
                "duration_seconds",
                "workspace_bytes",
                "compatibility_digest",
                "resource_phases",
            )
        ) or any(
            actual.metadata.get(name) != value
            for name, value in original.metadata.items()
        ):
            raise ValueError("saved overlap calibration changed original task evidence")
    return True


def admitted_inventory(
    root: Path, inventory: TemplateInventory
) -> tuple[TemplateInventory, tuple[PlanRejection, ...]]:
    failures = {
        key: PreparationFailure.load(path)
        for key in inventory.templates
        if (path := root / "failures" / f"{key}.lm").is_file()
    }
    return prune_failed_templates(inventory, failures)
