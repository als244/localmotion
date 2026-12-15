"""Fused token heads produce their gradients once, in forward."""

import mlops
import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional as F

from localmotion.pytorch import GraphPairPolicy
from localmotion.pytorch.capture.aot import capture_graph_pair
from localmotion_workloads.policies.text import retention


@pytest.mark.parametrize(
    "name", [None, "cost-input", "cost-attention", "attention-input"]
)
@pytest.mark.parametrize("variant", ["save", "recompute"])
@pytest.mark.parametrize("mode", ["frozen", "full", "lora"])
def test_fused_head_gradient_survives_partition(name, variant, mode):
    policy = GraphPairPolicy() if name is None else retention(name, chunked=True)
    torch.manual_seed(247)
    x = torch.randn(1, 7, 8, requires_grad=True)
    weight = torch.randn(13, 8, requires_grad=mode == "full")
    targets = torch.arange(7)[None]
    factors = (
        (torch.randn(3, 8, requires_grad=True), torch.randn(13, 3, requires_grad=True))
        if mode == "lora"
        else ()
    )
    args = (x, weight, targets, *factors)

    def objective(hidden, weight, targets, *adapters):
        a, b = adapters or (None, None)
        # Include an ordinary activation so the input policy still does replay.
        loss, _ = mlops.head_objective(
            hidden.sin(),
            weight,
            targets,
            objective="cross_entropy",
            inputs=(targets != 2, torch.ones_like(targets, dtype=torch.float32)),
            lora_a=a,
            lora_b=b,
            chunk_size=3,
        )
        return loss

    graph = make_fx(objective)(*args)
    pair = capture_graph_pair(
        graph,
        args,
        original_output=graph(*args),
        retention=policy.variant(variant),
        memory_budget=0.0 if variant == "recompute" else 1.0,
    )
    target = "mlops.head_objective_builtin_chunked_fwd.default"
    assert target in pair.forward.operator_targets
    assert target not in pair.backward.operator_targets
    assert target not in pair.retention.regenerated_operators

    loss, *saved = pair.forward.graph_module(*args)
    scale = torch.tensor(-0.25)
    actual = pair.backward.graph_module(*saved, scale)
    hidden = x.sin()
    logits = F.linear(hidden, weight)
    if factors:
        logits = logits + F.linear(F.linear(hidden, factors[0]), factors[1])
    expected = F.cross_entropy(
        logits[targets != 2], targets[targets != 2], reduction="sum"
    )
    torch.testing.assert_close(loss, expected)
    trainable = [arg for arg in args if arg.requires_grad]
    gradients = torch.autograd.grad(expected, trainable, grad_outputs=scale)
    torch.testing.assert_close(tuple(g for g in actual if g is not None), gradients)
