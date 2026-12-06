"""Bind shard-local optimizer tensors to their model and reduction storage."""

from dataclasses import replace
from typing import Any

from localmotion.build.optimizer import BuiltOptimizer
from localmotion.ir import ObjectRole, Persistence
from localmotion.parallelism.ownership import ParameterOwnership
from localmotion.pytorch.optimizer.artifacts import OptimizerTensorRole

from ..catalog import CompiledTasks
from .records import OptimizerObjectBinding, TrainingObjects
from .weight_publication import publish_compute_weight


def owned_optimizer(
    update: BuiltOptimizer,
    objects: TrainingObjects,
    parameters: tuple[ParameterOwnership, ...],
    completions: list[dict[str, Any]],
    compiled: CompiledTasks,
    collectives: dict[str, Any],
) -> tuple[TrainingObjects, dict[str, Any], dict[str, Any]]:
    """Full weights and owned compute views share one allocation, not two copies.

    The representative view starts at zero. Saved group metadata gives each
    worker its actual offset; local compiled math does not specialize that offset.
    Masters/moments have genuinely shard-sized independent allocations.
    """
    by_name = {item.name: item for item in parameters}
    mastered = {
        item.logical_name.removeprefix("compute.")
        for item in update.captured.bindings
        if item.role is OptimizerTensorRole.COMPUTE_COPY
    }
    gradients = {item["name"]: item["stored"] for item in completions}
    model_objects = {
        (item.name, item.component_path): item.object_id
        for item in objects.registrations
        if item.parameter
    }
    names = {f"gradient.{name}": value for name, value in gradients.items()}
    views: dict[str, Any] = {}
    publications, added = {}, []
    for binding in update.captured.bindings:
        role = binding.role
        if role is OptimizerTensorRole.GRADIENT or not binding.spillable:
            continue
        if role is OptimizerTensorRole.COMPUTE_COPY or (
            role is OptimizerTensorRole.PARAMETER and binding.name not in mastered
        ):
            name = binding.logical_name.removeprefix("compute.")
            parameter = by_name[name]
            model_id = model_objects[name, binding.component_path]
            if len(parameter.optimizer.groups[0]) == 1:
                # Local experts and replicated optimizers update the original
                # shape; no flattened shard view or publication is required.
                names[binding.name] = model_id
                continue
            names[binding.name], publications[binding.name] = publish_compute_weight(
                parameter,
                model_id,
                str(binding.tensor.dtype),
                binding.tensor.numel(),
                binding.tensor.element_size(),
                objects.catalog,
                compiled,
                collectives,
                views,
            )
        else:
            names[binding.name] = objects.catalog.add(
                binding.tensor,
                role=(
                    ObjectRole.PARAMETER
                    if role is OptimizerTensorRole.PARAMETER
                    else ObjectRole.OPTIMIZER_STATE
                ),
                persistence=Persistence.CHECKPOINT,
                retain_spill_copy=True,
            )
            added.append(
                OptimizerObjectBinding(
                    binding.name, names[binding.name], binding.role, binding.mutable
                )
            )
    return (
        replace(objects, optimizer_objects=(*objects.optimizer_objects, *added)),
        {"names": names, "owned_parameter_views": views},
        publications,
    )
