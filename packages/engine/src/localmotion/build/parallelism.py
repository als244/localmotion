"""Resolve the model inventory before capture or any live-resource setup."""

from collections.abc import Collection
from dataclasses import replace

from torch import nn

from localmotion.artifacts.program import Program
from localmotion.parallelism import Parallelism
from localmotion.parallelism.ownership import ParameterOwnership
from localmotion.parallelism.resolve import ParameterGeometry, resolve_parameters
from localmotion.pytorch.representations import tensor_components


def model_parallelism(
    model: nn.Module,
    parallelism: Parallelism | None,
    *,
    mapped_names: Collection[str] = (),
) -> tuple[Parallelism, tuple[ParameterOwnership, ...]]:
    spec = parallelism or Parallelism.dp()
    if not isinstance(spec, Parallelism):
        raise TypeError("parallelism must be Parallelism")
    tensors = (
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    )
    names: dict[int, list[str]] = {}
    values = {}
    for name, value in tensors:
        names.setdefault(id(value), []).append(name)
        values[id(value)] = value
    parameters = {
        id(value) for _, value in model.named_parameters(remove_duplicate=False)
    }
    geometry = tuple(
        ParameterGeometry(
            tuple(names[key]),
            tuple(value.shape),
            value.requires_grad,
            sum(
                {
                    leaf.untyped_storage()._cdata: leaf.untyped_storage().nbytes()
                    for _, leaf in tensor_components(value)
                }.values()
            ),
            parameter=key in parameters,
        )
        for key, value in values.items()
    )
    resolved = resolve_parameters(spec, geometry)
    if mapped_names and spec.world_size > 1:
        # Each rank reads its local kernel-visible mapping. An all-gather
        # would materialize a device copy of the selected parameter.
        local = tuple((rank,) for rank in range(spec.world_size))
        resolved = tuple(
            replace(
                item,
                compute_weights=replace(item.compute_weights, groups=local),
                optimizer=replace(item.optimizer, groups=local),
                gradients=replace(item.gradients, groups=local),
            )
            if any(name in mapped_names for name in item.names)
            else item
            for item in resolved
        )
    return spec, resolved


def attach_parallelism(
    program: Program, spec: Parallelism, parameters: tuple[ParameterOwnership, ...]
) -> Program:
    program = replace(
        program,
        parallelism=spec,
        bindings={
            **program.bindings,
            "parameter_ownership": [item.to_dict() for item in parameters],
        },
    )
    if spec.world_size > 1:
        from .lowering.shards import weight_shards

        return weight_shards(program, parameters)
    return program


def validate_step(
    spec: Parallelism, parameters: tuple[ParameterOwnership, ...]
) -> None:
    if spec.world_size == 1:
        return
    if any(
        item.trainable
        and item.gradients.groups != item.optimizer.groups
        and len(item.gradients.groups[0]) > 1
        for item in parameters
    ):
        raise NotImplementedError(
            "sharded gradients and optimizer data require the same storage "
            "groups; differing layouts need redistribution"
        )
