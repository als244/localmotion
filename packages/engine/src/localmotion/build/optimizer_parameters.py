"""Geometry-only local optimizer parameters, separate from model computation."""

import copy
from collections.abc import Collection, Mapping

import torch
from torch import nn

from localmotion.parallelism.ownership import ParameterOwnership
from localmotion.pytorch.optimizer.sandbox import optimizer_parameters
from localmotion.pytorch.optimizer.sharding import validate_flat_shards
from localmotion.pytorch.representations import is_wrapper, tensor_components


def local_optimizer_parameters(
    optimizer: torch.optim.Optimizer,
    names: dict[int, str],
    model_parameters: Mapping[str, nn.Parameter],
    trained: Collection[str],
    dtype: torch.dtype | None,
    ownership: Mapping[str, ParameterOwnership] | None = None,
) -> tuple[torch.optim.Optimizer, dict[int, str], dict[str, torch.Tensor]]:
    if dtype is None and not ownership:
        return optimizer, names, {}
    if dtype is not None and not dtype.is_floating_point:
        raise ValueError("master_dtype must be a floating-point dtype")
    sharded = {
        name: record.optimizer
        for name, record in (ownership or {}).items()
        if name in trained and len(record.optimizer.groups[0]) > 1
    }
    if sharded:
        validate_flat_shards(optimizer)
    replacements = {}
    copies: dict[str, torch.Tensor] = {}
    for parameter in optimizer_parameters(optimizer):
        name = names[id(parameter)]
        wrapped = is_wrapper(model_parameters[name])
        # A master widens ordinary parameter storage; it must not downgrade
        # model-required FP32 parameters in an otherwise BF16 model. Wrappers
        # explicitly choose dense optimizer storage independently of their
        # advertised logical dtype.
        target_dtype = (
            parameter.dtype
            if dtype is None
            else dtype
            if wrapped
            else torch.promote_types(parameter.dtype, dtype)
        )
        if name not in trained or (
            parameter.dtype == target_dtype and name not in sharded and not wrapped
        ):
            continue
        if name in sharded and optimizer.state.get(parameter):
            raise ValueError(
                "build sharded updates with an uninitialized optimizer; "
                "restore persistent optimizer tensors during execution"
            )
        shape = (sharded[name].capacity,) if name in sharded else tuple(parameter.shape)
        stride = (1,) if name in sharded else tuple(parameter.stride())
        owned = nn.Parameter(
            torch.empty_strided(
                shape,
                stride,
                dtype=target_dtype,
                device="meta",
            ),
            requires_grad=parameter.requires_grad,
        )
        replacements[id(parameter)] = owned
        if target_dtype != parameter.dtype or wrapped:
            copies[name] = (
                _compute_shard(
                    model_parameters[name],
                    sharded[name].capacity,
                    len(sharded[name].groups[0]),
                )
                if name in sharded
                else model_parameters[name]
            )
    if not replacements:
        return optimizer, names, copies
    # Replace every reference, including state keys or subclass-held references.
    result = object.__new__(type(optimizer))
    result.__dict__ = copy.deepcopy(optimizer.__dict__, replacements)
    # deepcopy also copies unchanged parameters; recover names by stable group order.
    result_names = {
        id(new): names[id(old)]
        for old, new in zip(
            optimizer_parameters(optimizer), optimizer_parameters(result), strict=True
        )
    }
    return result, result_names, copies


def _compute_shard(parameter: torch.Tensor, capacity: int, owners: int) -> torch.Tensor:
    """Construct the rank-local compute representation written by the optimizer.

    A block encoder supplies its shard wrapper and certifies that copy_ encodes
    complete, independent blocks. Check each physical leaf partitions the full
    representation before letting the collective publish its bytes.
    """
    if not is_wrapper(parameter):
        return torch.empty(capacity, dtype=parameter.dtype, device="meta")
    components = dict(tensor_components(parameter))
    make_shard = getattr(parameter, "__localmotion_optimizer_shard__", None)
    if make_shard is not None:
        if not parameter.is_contiguous() or capacity * owners != parameter.numel():
            raise ValueError(
                "packed optimizer shards require equal, complete encoding blocks"
            )
        result = make_shard(capacity)
        if (
            not isinstance(result, type(parameter))
            or result.shape != (capacity,)
            or result.dtype != parameter.dtype
            or result.device != parameter.device
        ):
            raise ValueError(
                "optimizer shard must preserve the tensor type and logical shard shape"
            )
        leaves = dict(tensor_components(result))
        if leaves.keys() != components.keys():
            raise ValueError(
                "optimizer shard must preserve its physical component paths"
            )
        for tensors in (components, leaves):
            if len({leaf.untyped_storage()._cdata for leaf in tensors.values()}) != len(
                tensors
            ):
                raise ValueError(
                    "packed optimizer shard components must have independent storage"
                )
        for path, full in components.items():
            part = leaves[path]
            if (
                part.dtype != full.dtype
                or part.device != full.device
                or not part.is_contiguous()
                or not full.is_contiguous()
                or part.storage_offset() != 0
                or full.storage_offset() != 0
                or part.numel() * owners != full.numel()
                or not part.numel()
                or part.untyped_storage().nbytes() != part.numel() * part.element_size()
                or full.untyped_storage().nbytes() != full.numel() * full.element_size()
            ):
                raise ValueError(
                    f"{'.'.join(path)}: owner ranges must cover whole encoding blocks"
                )
        return result
    if len(components) != 1 or not parameter.is_contiguous():
        raise NotImplementedError(
            "packed/scaled wrappers need an independent block encoding contract "
            "(__localmotion_optimizer_shard__) for sharded optimizer updates"
        )
    path, component = next(iter(components.items()))
    if component.shape != parameter.shape or not component.is_contiguous():
        raise NotImplementedError(
            "sharded optimizer compute copies require a shape-preserving payload "
            "or a shard contract"
        )
    result = parameter.reshape(-1)[:capacity].clone()
    leaves = dict(tensor_components(result))
    if (
        result.shape != (capacity,)
        or path not in leaves
        or len(leaves) != 1
        or leaves[path].shape != (capacity,)
        or leaves[path].dtype != component.dtype
        or not leaves[path].is_contiguous()
    ):
        raise NotImplementedError("tensor wrapper did not preserve its shard layout")
    return result
