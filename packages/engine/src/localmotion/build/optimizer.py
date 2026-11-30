"""Capture optimizer geometry and defaults without allocating model-sized state."""

from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from localmotion.artifacts._values import digest
from localmotion.diagnostics.progress import timed
from localmotion.errors import CaptureError
from localmotion.parallelism.ownership import ParameterOwnership
from localmotion.pytorch.optimizer import OptimizerCapture, capture_optimizer
from localmotion.pytorch.optimizer.artifacts import OptimizerTensorRole
from localmotion.pytorch.optimizer.bindings import tensor_bindings
from localmotion.pytorch.optimizer.capture import declare_optimizer_state
from localmotion.pytorch.optimizer.discovery import validate_optimizer_inputs
from localmotion.pytorch.optimizer.sandbox import (
    copy_optimizer_to_meta,
    optimizer_parameters,
)
from localmotion.pytorch.optimizer.staging import (
    training_parameter_stage_owners,
    training_parameters_with_gradients,
)
from localmotion.pytorch.optimizer.starts import (
    ConstantStart,
    HeldStart,
    NoStart,
    ParameterStart,
    StateStart,
    ValueStart,
)
from localmotion.pytorch.representations import is_wrapper

from .optimizer_parameters import local_optimizer_parameters
from .training_capture import TrainingCapture


@dataclass(frozen=True)
class BuiltOptimizer:
    captured: OptimizerCapture
    initialization: dict[str, Any]
    zero_lr_preserves_state: bool
    learning_rates: tuple[str, ...]
    gradient_scale_control: str | None = None


_optimizer_cache: ContextVar[dict[str, BuiltOptimizer] | None] = ContextVar(
    "localmotion_optimizer_capture_cache", default=None
)


@contextmanager
def reuse_optimizer_captures() -> Iterator[None]:
    """Deduplicate identical optimizer captures across sequential candidates."""
    token = _optimizer_cache.set({})
    try:
        yield
    finally:
        _optimizer_cache.reset(token)


def _optimizer_cache_key(
    named: Mapping[str, torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    trained: Collection[str],
    stage_owners: Mapping[str, Any],
    *,
    gradient_dtype: torch.dtype | None,
    master_dtype: torch.dtype | None,
    parameter_ownership: tuple[ParameterOwnership, ...],
    runtime_gradient_scale: bool,
) -> str | None:
    """Return a strict cache key when optimizer state/defaults are JSON-hashable."""
    by_id = {id(value): name for name, value in named.items()}
    groups = []
    for group in optimizer.param_groups:
        params = []
        for param in group.get("params", ()):
            name = by_id.get(id(param))
            if name is None:
                return None
            params.append(
                (
                    name,
                    tuple(param.shape),
                    str(param.dtype),
                    type(param).__qualname__,
                    bool(param.requires_grad),
                )
            )
        options: dict[str, Any] = {}
        for k, v in sorted(group.items()):
            if k == "params":
                continue
            if isinstance(v, torch.Tensor):
                if v.numel() > 16:
                    return None
                options[k] = {
                    "tensor": v.detach().cpu().tolist() if not v.is_meta else "meta",
                    "dtype": str(v.dtype),
                    "shape": list(v.shape),
                }
            elif isinstance(v, (bool, int, float, str, type(None))):
                options[k] = v
            elif isinstance(v, (list, tuple)) and all(
                isinstance(x, (bool, int, float, str, type(None))) for x in v
            ):
                options[k] = list(v)
            else:
                return None
        groups.append({"params": params, "options": options})
    if optimizer.state:
        return None
    ownership = [
        (item.name, repr(item))
        for item in sorted(parameter_ownership, key=lambda x: x.name)
    ]
    opt_type = f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
    return digest(
        {
            "optimizer_type": opt_type,
            "groups": groups,
            "trained": sorted(trained),
            "stage_owners": sorted(stage_owners.items()),
            "gradient_dtype": None if gradient_dtype is None else str(gradient_dtype),
            "master_dtype": None if master_dtype is None else str(master_dtype),
            "ownership": ownership,
            "runtime_gradient_scale": runtime_gradient_scale,
        }
    )


@timed("Capture optimizer")
def capture_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    training: TrainingCapture,
    *,
    gradient_dtype: torch.dtype | None,
    master_dtype: torch.dtype | None = None,
    parameter_ownership: tuple[ParameterOwnership, ...] = (),
    runtime_gradient_scale: bool = False,
) -> BuiltOptimizer:
    named = dict(model.named_parameters())
    trained = training_parameters_with_gradients(training.examples, named)
    validate_optimizer_inputs(named, optimizer)
    stage_owners = training_parameter_stage_owners(training.examples, named)
    cache = _optimizer_cache.get()
    cache_key = (
        None
        if cache is None
        else _optimizer_cache_key(
            named,
            optimizer,
            trained,
            stage_owners,
            gradient_dtype=gradient_dtype,
            master_dtype=master_dtype,
            parameter_ownership=parameter_ownership,
            runtime_gradient_scale=runtime_gradient_scale,
        )
    )
    if cache is not None and cache_key is not None and cache_key in cache:
        return cache[cache_key]
    copied, names = copy_optimizer_to_meta(
        optimizer, {id(value): name for name, value in named.items()}
    )
    if master_dtype is None and any(
        name in trained and is_wrapper(named[name]) for name in names.values()
    ):
        raise ValueError("trainable tensor-wrapper parameters require master_dtype")
    copied, names, compute_copies = local_optimizer_parameters(
        copied,
        names,
        named,
        trained,
        master_dtype,
        {item.name: item for item in parameter_ownership},
    )
    parameters = {names[id(value)]: value for value in optimizer_parameters(copied)}
    declared = declare_optimizer_state(parameters, copied, receives_gradient=trained)
    initialization: dict[str, Any] = {
        # Physical components do not define a generic chunkwise dequantizer.
        # The caller fills a wrapper's logical master through the same bounded
        # initializer as its payload/scales; execution never recreates the model.
        name: (
            {"kind": "external"}
            if is_wrapper(named[name])
            else {"kind": "parameter", "name": name}
        )
        for name in compute_copies
    }
    for entry in declared:
        parameter = parameters[entry.parameter_name]
        initialization[f"optimizer.{entry.parameter_name}.{entry.entry_name}"] = (
            _initial_value(entry.start, entry.parameter_name)
        )
        if entry.entry_name not in copied.state[parameter]:
            # Payloads remain geometry-only. Scalar controls are bounded CPU values.
            if not entry.shape:
                value = (
                    entry.start.value
                    if isinstance(entry.start, ConstantStart)
                    else entry.start.value.item()
                    if isinstance(entry.start, ValueStart)
                    else 0
                )
                tensor = torch.tensor(value, dtype=entry.dtype, device="cpu")
            else:
                tensor = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
            copied.state[parameter][entry.entry_name] = tensor
    for binding in tensor_bindings(copied, names, require_gradients=False):
        if binding.role is OptimizerTensorRole.HYPERPARAMETER:
            initialization[binding.name] = (
                {"kind": "external"}
                if binding.tensor.is_meta
                else _initial_value(ValueStart(binding.tensor), binding.name)
            )
    result = capture_optimizer(
        parameters,
        copied,
        receives_gradient=trained,
        parameter_stage_owners=stage_owners,
        gradient_dtype=gradient_dtype,
        compute_copies=compute_copies,
    )
    control = None
    if runtime_gradient_scale:
        from localmotion.pytorch.optimizer.scaling import with_gradient_scale

        result, control = with_gradient_scale(
            result, parameter_stage_owners=stage_owners
        )
        initialization[control] = {"kind": "constant", "value": 1.0}
    built = BuiltOptimizer(
        result,
        initialization,
        getattr(optimizer, "zero_lr_preserves_state", False) is True,
        tuple(
            f"optimizer_group.{index}.lr" for index in range(len(copied.param_groups))
        ),
        control,
    )
    if cache is not None and cache_key is not None:
        cache[cache_key] = built
    return built


def _initial_value(start: StateStart, parameter_name: str) -> dict[str, Any]:
    if isinstance(start, ConstantStart):
        return {"kind": "constant", "value": start.value}
    if isinstance(start, ParameterStart):
        return {"kind": "parameter", "name": parameter_name}
    if isinstance(start, ValueStart):
        if start.value.numel() > 1024:
            raise CaptureError("optimizer host initialization value is not bounded")
        return {"kind": "value", "value": start.value.tolist()}
    if isinstance(start, HeldStart):
        return {"kind": "external"}
    assert isinstance(start, NoStart)
    raise CaptureError(f"optimizer state needs a first-use initializer: {start.reason}")
