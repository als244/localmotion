"""Opaque providers declare saved forward state without engine name checks."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from localmotion.errors import CaptureError
from localmotion.pytorch import RetentionPolicy, RetentionRule
from localmotion.pytorch.capture.aot import capture_graph_pair


@torch.library.custom_op("localmotion_test_retention::selected_value", mutates_args=())
def selected_value(value: torch.Tensor) -> torch.Tensor:
    return value.exp()


@selected_value.register_fake
def selected_value_fake(value):
    return torch.empty_like(value)


def setup_context(ctx, inputs, output):
    ctx.save_for_backward(output)


def backward(ctx, gradient):
    (selected,) = ctx.saved_tensors
    return gradient * selected


selected_value.register_autograd(backward, setup_context=setup_context)
TARGET = torch.ops.localmotion_test_retention.selected_value.default


def graph_and_values():
    values = (torch.linspace(-0.5, 0.5, 7, dtype=torch.float64, requires_grad=True),)
    return make_fx(lambda x: selected_value(x).sum())(*values), values


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("override", [None, "retain", "recompute"])
def test_provider_default_and_explicit_override_preserve_vjp(
    monkeypatch, declared, override
):
    monkeypatch.setattr(TARGET, "retain_for_backward", declared, raising=False)
    graph, values = graph_and_values()
    policy = RetentionPolicy(
        default="recompute",
        rules=() if override is None else (RetentionRule(str(TARGET), override),),
    )
    pair = capture_graph_pair(
        graph, values, original_output=graph(*values), memory_budget=0, retention=policy
    )
    retain = declared if override is None else override == "retain"
    assert (str(TARGET) in pair.backward.operator_targets) is not retain
    with torch.no_grad():
        prepared = pair.forward.graph_module(*values)
        (gradient,) = pair.backward.graph_module(
            *prepared[-pair.saved_value_count :], torch.ones((), dtype=torch.float64)
        )
    torch.testing.assert_close(gradient, values[0].exp(), rtol=1e-12, atol=1e-12)


def test_provider_declaration_changes_capture_identity(monkeypatch):
    graph, _ = graph_and_values()
    policy = RetentionPolicy(default="recompute")
    before = policy.digest(graph)
    assert "forward_choices" not in policy.capture_identity(graph)
    monkeypatch.setattr(TARGET, "retain_for_backward", True, raising=False)
    assert policy.digest(graph) != before
    assert policy.capture_identity(graph)["forward_choices"] == [str(TARGET)]


@pytest.mark.parametrize("invalid", ["retain", 1, None])
def test_provider_declaration_requires_static_bool(monkeypatch, invalid):
    monkeypatch.setattr(TARGET, "retain_for_backward", invalid, raising=False)
    graph, _ = graph_and_values()
    with pytest.raises(CaptureError, match="must be a static bool"):
        RetentionPolicy().capture_identity(graph)


@torch.library.custom_op("localmotion_test_retention::values_and_stat", mutates_args=())
def values_and_stat(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rstd = (x.square().mean(-1) + 1e-5).rsqrt()
    return x * rstd.unsqueeze(-1), rstd


@values_and_stat.register_fake
def values_and_stat_fake(x):
    return x.new_empty(x.shape), x.new_empty(x.shape[:-1])


def _stat_setup(ctx, inputs, output):
    ctx.save_for_backward(*output)
    ctx.mark_non_differentiable(output[1])


def _stat_grad(ctx, grad, unused):
    y, stat = ctx.saved_tensors
    return (grad - y * (grad * y).mean(-1, keepdim=True)) * stat.unsqueeze(-1)


values_and_stat.register_autograd(_stat_grad, setup_context=_stat_setup)


@pytest.mark.parametrize("override", [None, "retain", "recompute"])
def test_provider_retains_one_tuple_output_and_whole_operator_rules_override(
    monkeypatch, override
):
    target = torch.ops.localmotion_test_retention.values_and_stat.default
    x = torch.linspace(-0.5, 0.5, 12, requires_grad=True).view(3, 4)
    module = make_fx(lambda x: values_and_stat(x)[0].square().sum())(x)
    policy = RetentionPolicy(
        default="recompute",
        rules=(RetentionRule(str(target), override),) if override else (),
    )
    before = policy.digest(module)
    monkeypatch.setattr(
        target, "retain_output_indices_for_backward", (1,), raising=False
    )
    assert policy.digest(module) != before
    pair = capture_graph_pair(
        module, (x,), original_output=module(x), memory_budget=0, retention=policy
    )
    saved = next(
        n for n in pair.forward.graph_module.graph.nodes if n.op == "output"
    ).args[0][-pair.saved_value_count :]
    observed = {
        n.args[1]
        for n in saved
        if n.args
        and isinstance(n.args[0], torch.fx.Node)
        and n.args[0].target == target
    }
    assert observed == (
        {0, 1} if override == "retain" else set() if override == "recompute" else {1}
    )
    assert (str(target) in pair.backward.operator_targets) == (override != "retain")
    with torch.no_grad():
        values = pair.forward.graph_module(x)
        (actual,) = pair.backward.graph_module(
            *values[-pair.saved_value_count :], torch.ones(())
        )
    normalized = x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    (reference,) = torch.autograd.grad(normalized.square().sum(), x)
    torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("invalid", [[1], (1, 1), (-1,), (True,), (2,)])
def test_provider_tuple_declaration_requires_distinct_return_indices(
    monkeypatch, invalid
):
    target = torch.ops.localmotion_test_retention.values_and_stat.default
    x = torch.ones(2, 4)
    graph = make_fx(lambda x: values_and_stat(x)[0])(x)
    monkeypatch.setattr(
        target, "retain_output_indices_for_backward", invalid, raising=False
    )
    with pytest.raises(CaptureError, match="distinct indices"):
        RetentionPolicy().capture_identity(graph)
