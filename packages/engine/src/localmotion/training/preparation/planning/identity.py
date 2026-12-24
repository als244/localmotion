"""Shared source and variant identities for planning and strict saved reuse."""

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.capture.allocation_coverage import (
    validate_allocation_coverage,
)
from localmotion.training.preparation.capture.templates import (
    TemplateCandidate,
    TemplateInventory,
    TemplateUse,
    validate_template,
)
from localmotion.training.preparation.planning.records import WorkerPlans


def validate_measurement(
    inventory: TemplateInventory, key: str, source: MeasuredProgram
) -> None:
    template = inventory.templates[key]
    validate_template(template, source.program)
    validate_allocation_coverage(template, source.program)
    if (
        source.metadata.get("preparation_template") != key
        or plain(
            source.metadata.get(
                "measurement_scenario", source.metadata.get("profiling_scenario")
            )
        )
        != template.signature()["scenario"]
        or plain(
            source.metadata.get(
                "measurement_options", source.metadata.get("profiling_options")
            )
        )
        != inventory.layouts.setup.config.preparation.measurement.to_dict()
        or source.metadata.get("external_headroom_bytes")
        != inventory.layouts.setup.config.preparation.external_headroom_bytes
    ):
        raise ValueError(
            "saved measurement policy/scenario differs from the prepared template"
        )
    if source.estimated_memory:
        raise ValueError("prepared operation family requires measured memory evidence")


def plan_identity(use: TemplateUse, ordering: StepDataOrdering | None) -> str:
    """A rank-local planning request, reusable across operation families."""
    return digest(
        {
            "template": use.template,
            "kind": use.kind,
            "count": use.count,
            **(
                {"prefetch_width": use.prefetch_width}
                if use.prefetch_width != 1
                else {}
            ),
            "ordering": None
            if ordering is None or use.kind not in ("step", "forward_backward")
            else ordering.label,
        }
    )


def execution_names(
    candidate: TemplateCandidate, ordering: StepDataOrdering | None
) -> WorkerPlans:
    """One invocation name for the complete set of rank-local Plan uses.

    Capture identities include logical rank and must remain distinct. Execution
    names instead identify the coordinated operation: peers must choose the same
    primary and compare the same named collective paths. Reuse is safe only when
    every rank's use matches, including count, traversal and capture identity.
    """

    def name(role: str) -> str | None:
        members = {
            str(rank): None if use is None else plan_identity(use, ordering)
            for rank, worker in sorted(candidate.workers.items())
            for use in (getattr(worker, role),)
        }
        if all(value is None for value in members.values()):
            return None
        if any(value is None for value in members.values()):
            raise ValueError("prepared workers disagree on operation dependencies")
        return digest(members)

    main = name("main")
    assert main is not None
    return WorkerPlans(main, name("optimizer"))


def candidate_identity(
    candidate: TemplateCandidate, ordering: StepDataOrdering | None
) -> str:
    shape = candidate.layout.candidate
    return digest(
        {
            "operation": candidate.layout.operation.to_dict(),
            "batch": shape.batch,
            **(
                {"capture_batch": shape.capture_batch}
                if shape.capture_batch is not None
                else {}
            ),
            "case": shape.case,
            "count": shape.count,
            "ordering": None if ordering is None else ordering.label,
        }
    )
