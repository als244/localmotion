"""Select routed expert banks and linear projections for LoRA.

Routed modules register factors alongside their expert weights. MLOps converts
selected linear projections into LoRA layers.
"""

from fnmatch import fnmatchcase

import torch
from torch import nn

from localmotion.pytorch.trainable import select_trainable
from localmotion_client import LoRA
from localmotion_workloads.lora.routed import add_factors
from localmotion_workloads.models.experts import ExpertBanks
from localmotion_workloads.models.families import BUILTINS, family


def configure_lora(
    model,
    *,
    rank=32,
    alpha=32.0,
    factor_dtype="bfloat16",
    targets=None,
    head="frozen",
    routed_experts=LoRA.routed_experts,
    shared_experts=None,
    split_projections=LoRA.split_projections,
    trainable_base=(),
):
    """Use the registered model family's adapter targets by default.

    Custom models without a preset select their linear projections and declared
    routed experts.

    Family defaults include shared MLP projections. Explicit module globs
    replace those defaults. Pass ``shared_experts=True`` to add shared MLPs
    to an explicit selection. Selecting a routed module adds factors
    alongside its expert weights. Embeddings, norms, routers, modules marked
    ``takes_lora=False`` and the head stay frozen by default. The head can be
    frozen, lora or full. ``trainable_base`` contains parameter globs.
    """
    from mlops.lora import LoRAConfig, apply_lora

    if head not in ("frozen", "lora", "full"):
        raise ValueError("head must be frozen, lora or full")
    if any(hasattr(module, "lora_config") for module in model.modules()):
        raise ValueError("model already contains LoRA modules")
    config = LoRAConfig(
        rank=rank,
        alpha=alpha,
        routed_experts=routed_experts,
        split_projections=split_projections,
        factor_dtype=getattr(torch, factor_dtype)
        if isinstance(factor_dtype, str)
        else factor_dtype,
    )
    modules = dict(model.named_modules())
    owners = [
        name for name, module in modules.items() if hasattr(module, "expert_shapes")
    ]
    closed = [
        name
        for name, module in modules.items()
        if getattr(module, "takes_lora", True) is False
    ]

    def within(name, roots):
        return next((root for root in roots if name.startswith(root + ".")), None)

    model_family = getattr(getattr(model, "config", None), "model_family", None)
    defaults = family(model_family) if model_family in BUILTINS else None
    if shared_experts is None:
        shared_experts = targets is None
    if targets is None:
        preset = getattr(
            model, "LORA_TARGETS", None if defaults is None else defaults.lora_targets
        )
        targets = [
            name
            for name, module in modules.items()
            if (preset is None or any(fnmatchcase(name, pattern) for pattern in preset))
            and (
                name in owners
                or (
                    isinstance(module, nn.Linear)
                    and name != "lm_head"
                    and within(name, owners) is None
                    and within(name, closed) is None
                )
            )
        ]
    selected = []
    for pattern in targets:
        names = [name for name in modules if fnmatchcase(name, pattern)]
        if not names:
            raise ValueError(f"target {pattern!r} matched no modules")
        selected += [name for name in names if name not in selected]
    if shared_experts:
        shared_preset = getattr(
            model,
            "LORA_SHARED_TARGETS",
            None if defaults is None else defaults.shared_expert_targets,
        )
        if defaults is not None and not shared_preset:
            shared_preset = ()
        selected += [
            name
            for name, module in modules.items()
            if isinstance(module, nn.Linear)
            and (owner := within(name, owners)) is not None
            and module is not getattr(modules[owner], "router", None)
            and (
                shared_preset is None
                or any(fnmatchcase(name, pattern) for pattern in shared_preset)
            )
            and name not in selected
        ]
    routed = [
        modules[name] for name in selected if hasattr(modules[name], "expert_shapes")
    ]
    if routed_experts == "none":
        routed = []
    if any(
        (banks := getattr(module, "experts", None)) is not None
        and not isinstance(banks, ExpertBanks)
        for module in routed
    ):
        raise ValueError("expert-parallel experts take no LoRA factors")
    dense = [name for name in selected if not hasattr(modules[name], "expert_shapes")]
    if head == "lora":
        dense.append("lm_head")
    if head == "full":
        trainable_base = [*trainable_base, "lm_head.weight"]
    if not dense and not routed and not trainable_base:
        raise ValueError("LoRA selection left no trainable targets")
    if dense:
        model = apply_lora(model, config, targets=dense, trainable_base=trainable_base)
    else:
        select_trainable(model, trainable_base)
    for module in routed:
        configure = getattr(module, "configure_expert_lora", None)
        if configure is None:
            add_factors(module, config)
        else:
            configure(config)
    return model
