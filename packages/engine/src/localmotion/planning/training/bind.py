"""Select an example traversal using only saved IR and call metadata."""

from dataclasses import replace

from localmotion.artifacts.program import Program
from localmotion.errors import PlanInfeasibleError
from localmotion.ir import MemoryLocation, ResidencySpec
from localmotion.step.ordering import StepDataOrdering
from localmotion_client.config.plan_candidates import OptimizerOrdering

from .communication import order_collectives
from .identity import canonicalize_tasks
from .optimizer import default_optimizer_ordering, place_optimizer
from .tasks import assemble_training


def bind_training(
    program: Program,
    ordering: StepDataOrdering | None = None,
    *,
    accumulate: bool = False,
    optimizer_ordering: OptimizerOrdering | None = None,
) -> Program:
    templates = program.bindings.get("training_templates")
    if templates is None:
        if ordering is not None or accumulate:
            raise ValueError("this Program does not have training example ordering")
        return program
    if optimizer_ordering is None:
        world_size = program.parallelism.world_size if program.parallelism else 1
        optimizer_ordering = default_optimizer_ordering(
            world_size, program.bindings.get("kind")
        )
    default = StepDataOrdering.depth_first(len(templates))
    ordering = ordering or default
    if not isinstance(ordering, StepDataOrdering):
        raise TypeError("ordering must be StepDataOrdering")
    constraints = program.bindings.get("ordering_constraints", ())
    if constraints and ordering != default:
        raise PlanInfeasibleError(
            "unsupported reordering: " + "; ".join(constraints),
            kind="ordering_constraints",
            diagnostics=tuple(constraints),
        )
    aliases = {item.object_id: item.alias_group_id for item in program.objects}
    gradients = tuple(
        item["gradient_object_id"] for item in program.bindings["gradients"]
    )
    if accumulate and program.bindings["kind"] == "step":
        raise ValueError("existing gradients apply only to forward/backward Programs")
    sequence = assemble_training(
        templates,
        aliases,
        ordering,
        device_id=program.devices[0].device_id,
        accumulate=accumulate,
        gradients=gradients,
    )
    sequence = place_optimizer(
        sequence,
        program.bindings.get("optimizer_templates", ()),
        ordering=optimizer_ordering,
        aliases=aliases,
        device_id=program.devices[0].device_id,
    )
    order_collectives(sequence)
    task_names = canonicalize_tasks(sequence)
    initial = {item.alias_group_id: item for item in program.initial_residency}
    for value in gradients:
        alias = aliases[value]
        if accumulate:
            initial[alias] = ResidencySpec(alias, MemoryLocation.SPILL)
        else:
            initial.pop(alias, None)
    return replace(
        program,
        tasks=tuple(sequence.tasks),
        initial_residency=tuple(initial.values()),
        task_alternative_groups=tuple(sequence.groups),
        bindings={
            **program.bindings,
            "entrypoints": sequence.entrypoints,
            "task_names": task_names,
            "transient_outputs": sequence.transient_outputs,
            "ordering": ordering.to_dict(),
            "accumulate_gradients": accumulate,
            "optimizer_ordering": optimizer_ordering,
        },
    )
