"""Inspect a registered workload without allocating model tensors."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from threading import RLock
from typing import TYPE_CHECKING

from localmotion.training.components import load_registry
from localmotion_client import ParameterInfo, ParameterSummary, TrainingSetup
from localmotion_client.protocol.training import ResolvedTraining

if TYPE_CHECKING:
    from torch import nn

    from localmotion.training.components import Registry


# Some registered constructors temporarily set PyTorch's process-wide default dtype.
_construction_lock = RLock()


def _inventory(model: nn.Module) -> tuple[ParameterInfo, ...]:
    from localmotion.pytorch.representations import is_wrapper, tensor_components

    names: dict[int, list[str]] = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        names[id(parameter)].append(name)
    return tuple(
        ParameterInfo(
            name,
            tuple(names[id(parameter)][1:]),
            tuple(parameter.shape),
            str(parameter.dtype).removeprefix("torch."),
            parameter.requires_grad,
            tuple(
                dict.fromkeys(
                    str(leaf.dtype).removeprefix("torch.")
                    for _, leaf in tensor_components(parameter)
                )
            )
            if is_wrapper(parameter)
            else (),
        )
        for name, parameter in model.named_parameters()
    )


def parameter_summary(
    workload: TrainingSetup | ResolvedTraining,
    *,
    packages: Sequence[str] = ("localmotion-workloads",),
) -> ParameterSummary:
    """Describe the logical model and optimizer before building a training run.

    Resolves the installed components and constructs the model on PyTorch's
    meta device. A pretrained workload resolves checkpoint metadata and honors
    explicit checksum verification. Tied parameters count once. The inventory
    excludes buffers and optimizer state. Print the result for grouped counts
    or inspect its individual rows.

    Parameters
    ----------
    workload : TrainingSetup or ResolvedTraining
        Workload supplying the model, precision, trainability and optimizer.
    packages : sequence of str, optional
        Installed distributions supplying the components.

    Returns
    -------
    ParameterSummary
        Logical counts, trainable and frozen names, and optimizer settings.
    """
    return summarize_workload(load_registry(packages), workload)


def summarize_workload(
    registry: Registry, workload: TrainingSetup | ResolvedTraining
) -> ParameterSummary:
    """Use the same logical inventory for inspection and a registered Build."""
    import torch

    model = workload.model
    if (
        isinstance(workload, TrainingSetup)
        and model.initialize is not None
        and model.initialize.kind == "pretrained"
    ):
        model, _, _ = registry.resolve_model_reference(model)
    assert model.name is not None
    resolved = registry.resolve_model(model.name, settings=model, logical=True)
    with _construction_lock, torch.device("meta"):
        parameters = _inventory(resolved.create())
    optimizer = workload.optimizer
    if optimizer is not None:
        resolved_opt = registry.resolve_optimizer(optimizer.name, settings=optimizer)
        assert resolved_opt.settings is not None
        precision = {
            key: value
            for key, value in resolved_opt.config.items()
            if key.endswith(("_dtype", "_rounding"))
        }
        precision.update(resolved_opt.settings.precision)
        for key, dtype in (
            ("gradient_dtype", resolved_opt.gradient_dtype),
            ("master_dtype", resolved_opt.master_dtype),
        ):
            if dtype is not None:
                precision.setdefault(key, dtype)
        optimizer = replace(resolved_opt.settings, precision=precision)
    compute = resolved.config.get("compute_dtype", model.precision.get("compute_dtype"))
    return ParameterSummary(
        resolved.component.id,
        compute if isinstance(compute, str) else None,
        model.lora,
        optimizer,
        parameters,
    )
