"""LoRA factors for routed expert projections and their PyTorch reference.

Each module's ``expert_shapes`` declaration supplies the gate/up and down bank
shapes as ``[experts, out, in]``, including during sharded construction.
The bank stores the four factors alongside its LoRA configuration.
Shared outer factors have a singleton expert axis.
"""

import torch
from torch import nn
from torch.nn import functional as F

from localmotion_workloads.models.experts import ExpertBanks

#: The factors' attribute names: gate/up then down, A then B.
FACTORS = ("lora_gate_up_a", "lora_gate_up_b", "lora_down_a", "lora_down_b")


def add_factors(module: nn.Module, config) -> None:
    """Register and initialize LoRA factors alongside the expert weights."""

    from mlops.lora.experts import factor_shapes

    options = {"device": next(module.parameters()).device, "dtype": config.factor_dtype}
    shapes = factor_shapes(*module.expert_shapes, config.rank, config.routed_experts)
    banks = getattr(module, "experts", None)
    owner = banks if isinstance(banks, ExpertBanks) else module
    for name, shape in zip(FACTORS, shapes, strict=True):
        owner.register_parameter(name, nn.Parameter(torch.empty(shape, **options)))
    owner.lora_config = config
    reset_factors(owner)


def reset_factors(module: nn.Module) -> None:
    """Each A from a normal of standard deviation ``in ** -0.5``, each B zero,
    so the experts start at their base's output."""

    for prefix in ("lora_gate_up", "lora_down"):
        a, b = getattr(module, f"{prefix}_a"), getattr(module, f"{prefix}_b")
        nn.init.normal_(a, std=a.shape[2] ** -0.5)
        nn.init.zeros_(b)


def factors(module: nn.Module) -> tuple[torch.Tensor, ...]:
    """The module's factors in the order the expert kernels take them."""

    return tuple(getattr(module, name) for name in FACTORS)


def expert_lora(
    hidden,
    residual,
    router_weight,
    gate_up,
    down,
    a13,
    b13,
    a2,
    b2,
    *,
    top_k,
    routing_mode,
    scale,
    compute_precision=None,
):
    """Evaluate dense expert banks and adapters in their native tensor dtype."""
    if compute_precision is not None and not (
        compute_precision == "bf16" and hidden.dtype == torch.bfloat16
    ):
        raise ValueError(
            f"PyTorch routed LoRA with {hidden.dtype} inputs cannot model "
            f"compute_precision={compute_precision!r}"
        )
    flat = hidden.reshape(-1, hidden.shape[-1])
    logits = F.linear(flat.to(router_weight.dtype), router_weight).float()
    probabilities = logits.softmax(-1)
    _, order = torch.sort(logits, descending=True, stable=True)
    ids = order[:, :top_k]
    weights = (
        probabilities.gather(1, ids)
        if routing_mode == "softmax_then_topk"
        else logits.gather(1, ids).softmax(-1)
    )
    counts = torch.zeros(gate_up.shape[0], dtype=torch.int64, device=hidden.device)
    counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
    auxiliary = (
        gate_up.shape[0]
        * ((counts.float() / ids.numel()) * probabilities.mean(0)).sum()
    )
    output = torch.zeros_like(flat, dtype=torch.float32)
    shared = a13.shape[1] == 2 * b13.shape[2]
    for expert in range(gate_up.shape[0]):
        if shared:
            delta = torch.cat(
                [
                    F.linear(F.linear(flat, a.to(flat.dtype)), b.to(flat.dtype))
                    for a, b in zip(a13[0].chunk(2), b13[expert].chunk(2), strict=True)
                ],
                dim=-1,
            )
        else:
            delta = F.linear(
                F.linear(flat, a13[expert].to(flat.dtype)), b13[expert].to(flat.dtype)
            )
        h13 = F.linear(flat, gate_up[expert]) + scale * delta
        gate, up = h13.chunk(2, -1)
        active = F.silu(gate.float()).to(gate.dtype) * up
        y = F.linear(active, down[expert]) + scale * F.linear(
            F.linear(active, a2[expert].to(active.dtype)),
            b2[0 if shared else expert].to(active.dtype),
        )
        coefficient = (weights * (ids == expert)).sum(-1)
        output = output + coefficient[:, None] * y.float()
    return (
        (residual.reshape_as(flat).float() + output)
        .to(hidden.dtype)
        .reshape_as(hidden),
        auxiliary,
        counts,
        probabilities.sum(0),
    )
