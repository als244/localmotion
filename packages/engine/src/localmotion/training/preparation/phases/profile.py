"""Measure a resolved training template with its allocation declarations."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from localmotion import (
    ProfiledProgram,
    Program,
    TaskProfileCache,
    apply_profiles,
    measure_program,
)
from localmotion.build.finalize import finalize_tasks, is_finalized
from localmotion.operator_preparation.lifecycle import BuildPreparations
from localmotion.pytorch.accelerator import resolve_device
from localmotion.task.profiling import ProfilingOptions
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
    validate_allocation_coverage,
)
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    validate_template,
)


def finalize_template_program(
    inventory: TemplateInventory,
    template_id: str,
    program: Program,
    *,
    device: str = "cuda",
    rank_map: Mapping[int, int] | None = None,
) -> Program:
    """Finalize an unfinalized template Program on the target GPU."""
    if is_finalized(program):
        return program
    template = inventory.templates[template_id]
    validate_template(template, program)
    validate_allocation_coverage(template, program)
    target = resolve_device(device)
    with closing(
        BuildPreparations(template.model_build.operator_preparation, target)
    ) as preparations:
        finalized = finalize_tasks(
            program, target, rank_map=rank_map, preparations=preparations
        )
    return replace(
        finalized,
        bindings={
            **finalized.bindings,
            "allocation_coverage": allocation_coverage(template, finalized),
        },
    )


def profile_template(
    inventory: TemplateInventory,
    template_id: str,
    program: Program,
    *,
    device: str = "cuda",
    rank_map: Mapping[int, int] | None = None,
    cache: TaskProfileCache | None = None,
) -> ProfiledProgram:
    """Measure one saved form with exact resolved policy and scenario provenance."""
    template = inventory.templates[template_id]
    if not is_finalized(program):
        program = finalize_template_program(
            inventory, template_id, program, device=device, rank_map=rank_map
        )
    validate_template(template, program)
    validate_allocation_coverage(template, program)
    profiles = measure_program(
        program,
        device=device,
        rank_map=rank_map,
        options=ProfilingOptions.from_dict(
            inventory.layouts.setup.config.preparation.profiling.to_dict()
        ),
        cache=cache,
        external_headroom_bytes=(
            inventory.layouts.setup.config.preparation.external_headroom_bytes
        ),
    )
    profiles.metadata["preparation_template"] = template.id
    return apply_profiles(program, profiles)


def run(directory: str | Path) -> None:
    from localmotion.training.preparation.phases.operations import profile

    profile(directory)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
