"""The BF16 base experts use the same row boundaries and routes as LoRA."""

from math import ceil

import pytest
import torch
from mlops.providers.builtin import moe_composed as builtin
from mlops.providers.sonicmoe import moe_composed as sonic
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_composition import executable
from localmotion.pytorch.capture.aot import capture_graph_pair
from localmotion.pytorch.chunking.regions import region_artifact
from localmotion_workloads.policies.text import chunks, retention
from workload_tests.policies.test_sonic_axis_chunking import Calls, close, inputs_for


def operations(provider):
    if provider is sonic:
        return "sonicmoe_up", "moe_sonicmoe_finish"
    return "lora_grouped_linear", "moe_builtin_grouped_gemm_finish"


def region(*values, mode, provider):
    return provider.apply(*values, top_k=2, routing_mode=mode)


def captured(inputs, *, projection, expert, variant, policy, mode, provider):
    batch, sequence = inputs[0].shape[:2]
    config = chunks(
        sequence_length=sequence,
        batch_size=batch,
        chunk_size=projection,
        expert_chunk_size=expert,
    )
    with FakeTensorMode(allow_non_fake_inputs=True) as fake:
        values = tuple(fake.from_tensor(value) for value in inputs)
        graph = make_fx(lambda *args: region(*args, mode=mode, provider=provider))(
            *values
        )
        pair = capture_graph_pair(
            graph,
            values,
            original_output=graph(*values),
            retention=getattr(retention(policy, chunked=True), variant),
        )
        forward = region_artifact(
            pair.forward, config, stage_id="layer", variant=variant
        )
        domains = forward.regions.output_domains
        backward = region_artifact(
            pair.backward,
            config,
            stage_id="layer",
            variant=variant,
            input_domains=(
                *domains[-pair.saved_value_count :],
                domains[0],
                domains[1],
                domains[3],
            ),
            domain_rules=forward.regions.domain_rules,
        )
    return pair, forward, backward


def base_inputs(batch=1, distribution="random", device="cpu"):
    inputs = inputs_for(batch, distribution, device=device)[:5]
    inputs[3].requires_grad_(True)
    inputs[4].requires_grad_(True)
    return inputs


@pytest.mark.parametrize("variant", ["save", "recompute"])
@pytest.mark.parametrize("policy", ["cost-input", "attention-input", "cost-attention"])
@pytest.mark.parametrize("projection,expert", [(7, 13), (13, 7), (37, 13)])
@pytest.mark.parametrize("provider", [sonic, builtin], ids=["sonic", "builtin"])
def test_native_expert_chunk_boundaries(variant, policy, projection, expert, provider):
    pair, forward, backward = captured(
        base_inputs(),
        provider=provider,
        projection=projection,
        expert=expert,
        variant=variant,
        policy=policy,
        mode="topk_then_softmax",
    )
    assert "mlops.lora_route.default" not in pair.backward.operator_targets
    up, finish = operations(provider)
    for artifact, targets in (
        (forward, (f"{up}_fwd", f"{finish}_fwd")),
        (backward, (f"{up}_fwd", f"{finish}_bwd", f"{up}_bwd")),
    ):
        for target in targets:
            regions = [
                child
                for child in artifact.regions.children
                if f"mlops.{target}.default" in child.operator_targets
            ]
            assert regions and all(
                child.chunking and child.chunking.size == expert for child in regions
            )


def reference(x, residual, router, gate_up, down, mode):
    """Dense PyTorch reference, including unselected experts and joint statistics."""
    flat = x.flatten(0, 1).float()
    logits = flat @ (router.bfloat16() if flat.is_cuda else router).float().T
    probabilities = logits.softmax(-1)
    top, ids = logits.topk(2, dim=-1)
    scores = (
        top.softmax(-1) if mode == "topk_then_softmax" else probabilities.gather(1, ids)
    )
    result = residual.flatten(0, 1).float()
    for i in range(len(router)):
        g, u = (flat @ gate_up[i].float().T).chunk(2, -1)
        rows = (torch.nn.functional.silu(g) * u) @ down[i].float().T
        result = result + rows * (scores * (ids == i)).sum(1, keepdim=True)
    counts = torch.bincount(ids.flatten(), minlength=len(router))
    aux = len(router) * (counts.float() / ids.numel() * probabilities.mean(0)).sum()
    return result.view_as(x).to(x.dtype), aux, counts, probabilities.sum(0)


@pytest.mark.parametrize("variant", ["save", "recompute"])
@pytest.mark.parametrize("mode", ["topk_then_softmax", "softmax_then_topk"])
@pytest.mark.parametrize("batch,distribution", [(1, "random"), (2, "single_pair")])
@pytest.mark.parametrize(
    "provider,device",
    [
        (builtin, "cpu"),
        pytest.param(builtin, "cuda", marks=pytest.mark.cuda),
        pytest.param(sonic, "cuda", marks=pytest.mark.cuda),
    ],
    ids=["cpu", "builtin", "sonic"],
)
def test_base_chunks_forward_and_vjp(
    batch, distribution, mode, variant, provider, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if provider is sonic and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires H100 SonicMoE provider qualification")
    inputs = base_inputs(batch, distribution, device)
    up, finish = operations(provider)
    projection, expert = 7, 13
    pair, forward, backward = captured(
        inputs,
        projection=projection,
        expert=expert,
        variant=variant,
        policy="cost-input",
        mode=mode,
        provider=provider,
    )
    torch.manual_seed(129)
    upstream = (
        torch.randn_like(inputs[0]),
        torch.tensor(1.7, device=device),
        torch.randn(8, device=device),
    )
    with torch.no_grad(), Calls() as calls:
        actual = executable(forward)(*inputs)
        n = ceil(inputs[0].shape[1] / expert)
        assert calls.counts[f"mlops.{up}_fwd.default"] == n
        calls.counts.clear()
        gradients = executable(backward)(*actual[-pair.saved_value_count :], *upstream)
        assert calls.counts["mlops.lora_route.default"] == 0
        assert calls.counts[f"mlops.{up}_bwd.default"] == n
        assert calls.counts[f"mlops.{finish}_bwd.default"] == n
    for label, expected in (
        ("unchunked", region(*inputs, mode=mode, provider=provider)),
        ("dense", reference(*inputs, mode)),
    ):
        expected_grads = torch.autograd.grad(
            (expected[0], expected[1], expected[3]), inputs, upstream
        )
        torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
        for index in (1, 3):
            torch.testing.assert_close(
                actual[index], expected[index], rtol=2e-6, atol=2e-6
            )
        errors = [
            close(
                a, b.detach(), bound=0.02 if label == "unchunked" else 0.03, name=name
            )
            for a, b, name in zip(
                (actual[0], *gradients),
                (expected[0], *expected_grads),
                ("output", "hidden", "residual", "router", "gate_up", "down"),
                strict=True,
            )
        ]
        print(label, mode, variant, distribution, errors)


@pytest.mark.parametrize(
    "provider,device",
    [
        (builtin, "cpu"),
        pytest.param(builtin, "cuda", marks=pytest.mark.cuda),
        pytest.param(sonic, "cuda", marks=pytest.mark.cuda),
    ],
    ids=["cpu", "builtin", "sonic"],
)
def test_expert_reductions_preserve_fp32_weight_gradients(provider, device):
    """Compare the actual FP32 products before autograd's BF16 leaf casts."""
    from mlops.dispatch import weight_gradients_at

    from localmotion.pytorch.capture.gradients.precision import cast_gradient_outputs

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if provider is sonic and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires H100 SonicMoE provider qualification")

    inputs = base_inputs(device=device)
    inputs[2].requires_grad_(False)

    def layer(*args):
        return region(*args, mode="topk_then_softmax", provider=provider)[0]

    options = chunks(
        sequence_length=37, batch_size=1, chunk_size=7, expert_chunk_size=13
    )
    with (
        weight_gradients_at(torch.float32),
        FakeTensorMode(allow_non_fake_inputs=True) as fake,
    ):
        values = tuple(fake.from_tensor(i) for i in inputs)
        pair = capture_graph_pair(
            make_fx(layer)(*values),
            values,
            original_output=layer(*values),
            retention=retention("cost-input", chunked=True).save,
        )
        plain = cast_gradient_outputs(pair.backward, (3, 4), torch.float32)
        forward = region_artifact(pair.forward, options, stage_id="moe", variant="save")
        domains = forward.regions.output_domains
        backward = region_artifact(
            plain,
            options,
            stage_id="moe",
            variant="save",
            input_domains=(*domains[-pair.saved_value_count :], domains[0]),
            domain_rules=forward.regions.domain_rules,
        )
    torch.manual_seed(917)
    with torch.no_grad():
        dy = torch.randn_like(inputs[0])
        for fwd, bwd in [(pair.forward, plain), (forward, backward)]:
            result = executable(fwd)(*inputs)
            grads = executable(bwd)(*result[-pair.saved_value_count :], dy)
            if fwd is pair.forward:
                baseline = grads
        assert grads[2] is None
        for name, index in (("gate_up", 3), ("down", 4)):
            assert grads[index].dtype == torch.float32
            error = close(grads[index], baseline[index], bound=1e-5, name=name)
            print("fp32", provider.__name__, name, error)
