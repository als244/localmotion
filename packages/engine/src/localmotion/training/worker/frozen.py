"""CPU-only base provenance; unchanged-storage proof stays in the checkpoint codec."""

from collections.abc import Sequence
from dataclasses import replace

from localmotion.checkpoint.frozen import omitted_from_programs
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion_client.protocol.frozen import FrozenBase
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.training import ResolvedTraining


def validate_base(base: FrozenBase, configuration: ResolvedTraining) -> None:
    if replace(configuration.model, initialize=base.model.initialize) != base.model:
        raise ValueError("checkpoint frozen base differs from the resolved model")
    if configuration.execution.verify_restore_model_code:
        installed = configuration.component_sources["model"]
        if installed != base.source:
            raise ValueError(
                "checkpoint frozen base model code differs from the installed model "
                f"(saved {base.source}, installed {installed})"
            )


def omits_frozen_parameters(family: PreparedPlans) -> bool:
    """Whether any worker's checkpoints can refer to frozen initializer storage."""
    for plans in family.plans.values():
        primary = min(plans)
        program = plans[primary].program
        if any(
            row["parameter"] and not row.get("trainable", True)
            for row in program.bindings["registrations"]
        ) and omitted_from_programs(
            program, (p.program for name, p in plans.items() if name != primary)
        ):
            return True
    return False


def fresh_base(
    family: PreparedPlans, weights: Sequence[ArtifactRef]
) -> FrozenBase | None:
    """Record initialization only when at least one owned frozen tensor is omitted."""
    if not omits_frozen_parameters(family):
        return None
    setup = family.inventory.layouts.setup
    model = setup.config.model
    initial = model.initialize
    if initial is None:
        raise ValueError("worker creation requires explicit weights or a checkpoint")
    artifact = next((ref for ref in weights if ref.id == initial.reference), None)
    return FrozenBase(
        model, setup.model.source, artifact if initial.kind == "artifact" else None
    )
