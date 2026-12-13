"""Provider row contracts preserve routed values, statistics and explicit VJPs."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from engine_tests.pytorch.chunking.test_axis_vjp import executable
from engine_tests.pytorch.chunking.test_composition import executable as execute_regions
from localmotion.pytorch.capture.aot import capture_graph_pair
from localmotion.pytorch.capture.artifacts import GraphArtifact, TensorGeometry
from localmotion.pytorch.chunking import AxisChunks, ChunkAxis, StageInfo
from localmotion.pytorch.chunking.regions import region_artifact
from localmotion.pytorch.chunking.transform import chunk_artifact
from localmotion.task.inputs import TaskInputRole
from localmotion.training.components import load_registry
from localmotion_workloads.integrations.mlops import operator_chunk_rules
from localmotion_workloads.policies.text import retention
from localmotion_workloads.policies.text.chunking import TextAxisChunks, is_barrier


@pytest.mark.parametrize("provider", ["fla", "fla_ieee", "cula"])
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_kimi_recurrence_is_a_complete_sequence_boundary(provider, direction):
    assert is_barrier(f"mlops.kimi_delta_attention_{provider}_{direction}.default")


@pytest.mark.parametrize("provider", ["builtin_grouped_gemm", "sonicmoe"])
def test_moe_with_embedded_sequence_lengths_stays_whole(provider):
    for entry in (
        "fwd",
        "bwd",
        "prepare_fwd",
        "finish_fwd",
        "prepare_bwd",
        "finish_bwd",
    ):
        assert is_barrier(f"mlops.moe_{provider}_{entry}.default")
    assert not is_barrier("mlops.lora_grouped_linear_fwd.default")


@pytest.mark.cuda
@pytest.mark.parametrize("budget", [0.0, 1.0])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("precision", ["fp32", "activation"])
def test_mhc_stream_expansion_preserves_token_coordinates_and_vjps(
    budget, batch, precision
):
    from mlops import mhc_combine
    from mlops.dispatch import deterministic_kernels

    torch.manual_seed(731)
    inputs = tuple(
        torch.randn(*shape, device="cuda", dtype=dtype).requires_grad_()
        for shape, dtype in (
            ((batch * 37, 64), torch.bfloat16),
            ((batch * 37, 4, 64), torch.bfloat16),
            ((batch * 37, 4), torch.float32),
            ((batch * 37, 4, 4), torch.float32),
        )
    )

    def region(*values):
        return mhc_combine(*values, coefficient_precision=precision)

    with deterministic_kernels(True):
        pair = capture_graph_pair(
            make_fx(region)(*inputs),
            inputs,
            original_output=region(*inputs),
            memory_budget=budget,
        )
        axis = ChunkAxis(0, before=batch)
        config = AxisChunks(
            11, {i: axis for i in range(4)}, rules=operator_chunk_rules(batch)
        )
        forward = chunk_artifact(pair.forward, (axis,) * 4, 37, config)
        with torch.no_grad():
            expected = pair.forward.graph_module(*inputs)
            actual = executable(forward)(*inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            saved = forward.chunking.outputs[-pair.saved_value_count :]
            backward = chunk_artifact(pair.backward, (*saved, axis), 37, config)
            tangent = torch.randn_like(expected[0])
            reference = pair.backward.graph_module(
                *expected[-pair.saved_value_count :], tangent
            )
            gradients = executable(backward)(
                *actual[-pair.saved_value_count :], tangent
            )
            torch.testing.assert_close(gradients, reference, rtol=0, atol=0)


def test_text_policy_slices_head_major_attention_before_residual_projection():
    attention = torch.randn(2, 17, 3, 5, dtype=torch.float64).transpose(1, 2)
    residual = torch.randn(2, 17, 15, dtype=torch.float64)
    weight = torch.randn(15, 15, dtype=torch.float64)
    inputs = (attention, residual, weight)

    def region(attention, residual, weight):
        return (residual + attention.transpose(1, 2).view(2, 17, 15) @ weight,)

    graph = make_fx(region)(*inputs)
    config = TextAxisChunks(17, 2, 7).configure_stage(
        StageInfo(
            "projection",
            (),
            tuple(TensorGeometry.from_tensor(x) for x in inputs),
            (
                TaskInputRole.ACTIVATION,
                TaskInputRole.ACTIVATION,
                TaskInputRole.PARAMETER,
            ),
            tuple(str(n.target) for n in graph.graph.nodes if n.op == "call_function"),
            False,
        )
    )
    assert config is not None
    assert dict(config.inputs) == {0: ChunkAxis(2), 1: ChunkAxis(1)}
    full = GraphArtifact.capture(
        kind="forward", graph_module=graph, example_inputs=inputs
    )
    chunked = chunk_artifact(full, (ChunkAxis(2), ChunkAxis(1), None), 17, config)
    torch.testing.assert_close(executable(chunked)(*inputs), region(*inputs))


@pytest.mark.cuda
@pytest.mark.parametrize("budget", [0.0, 1.0])
def test_linear_attention_head_groups_preserve_complete_packed_recurrence(budget):
    if not torch.cuda.is_available():
        pytest.skip("requires device provider kernels")
    import importlib

    from mlops.dispatch import deterministic_kernels

    provider = importlib.import_module("mlops.providers.fla.hybrid")
    generator = torch.Generator(device="cuda").manual_seed(731)

    def draw(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", generator=generator, dtype=dtype)

    with torch.no_grad():
        values = (
            torch.nn.functional.normalize(draw(259, 4, 32), dim=-1),
            torch.nn.functional.normalize(draw(259, 4, 32), dim=-1),
            draw(259, 8, 32),
            draw(259, 8).sigmoid(),
            draw(259, 8),
            draw(8, dtype=torch.float32) * 0.1,
            draw(8, dtype=torch.float32) * 0.1,
        )
    inputs = (
        *(value.requires_grad_() for value in values),
        torch.tensor([0, 128, 259], dtype=torch.int64, device="cuda"),
        torch.tensor(
            [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2]],
            dtype=torch.int64,
            device="cuda",
        ),
    )
    variant = "save" if budget else "recompute"
    config = TextAxisChunks(
        259, 1, 7, (variant,), linear_attention_head_chunk_size=3
    ).configure_stage(
        StageInfo(
            "recurrence",
            (),
            tuple(TensorGeometry.from_tensor(value) for value in inputs),
            (TaskInputRole.ACTIVATION,) * 5
            + (TaskInputRole.PARAMETER,) * 2
            + (TaskInputRole.CONTROL,) * 2,
            ("mlops.linear_attention_fla_gated_delta_rule_fwd.default",),
            False,
        )
    )
    assert config is not None

    def region(*values):
        return provider.linear_apply(*values, scale=32**-0.5)

    with deterministic_kernels(True):
        pair = capture_graph_pair(
            make_fx(region)(*inputs),
            inputs,
            original_output=region(*inputs),
            memory_budget=budget,
        )
        forward = chunk_artifact(
            pair.forward,
            tuple(config.inputs.get(i) for i in range(len(inputs))),
            4,
            config,
        )
        with torch.no_grad():
            expected = pair.forward.graph_module(*inputs)
            actual = executable(forward)(*inputs)
            saved = forward.chunking.outputs[-pair.saved_value_count :]
            backward = chunk_artifact(
                pair.backward, (*saved, ChunkAxis(1, after=2)), 4, config
            )
            tangent = torch.randn_like(expected[0])
            full = pair.backward.graph_module(
                *expected[-pair.saved_value_count :], tangent
            )
            gradients = executable(backward)(
                *actual[-pair.saved_value_count :], tangent
            )
        # Exercise the registered text policy after differentiation. Region
        # placeholders can be in a different order from provider operands.
        policy = (
            load_registry(["localmotion-workloads"])
            .resolve_policy(
                "localmotion/text_chunks@1",
                kind="chunking",
                config={
                    "token_capacity": 259,
                    "chunk_size": 7,
                    "linear_attention_head_chunk_size": 3,
                },
            )
            .create()
        )
        fwd = region_artifact(pair.forward, policy, stage_id="linear", variant=variant)
        bwd = region_artifact(pair.backward, policy, stage_id="linear", variant=variant)
        for task, direction in ((fwd, "fwd"), (bwd, "bwd")):
            target = f"mlops.linear_attention_fla_gated_delta_rule_{direction}.default"
            assert any(target in r.operator_targets for r in task.regions.children)
            for region in task.regions.children:
                if target in region.operator_targets:
                    assert region.chunking.identity["rows"] == 4
                    assert region.chunking.identity["chunk_size"] == 3
        out = execute_regions(fwd)(*inputs)
        adjoints = execute_regions(bwd)(*out[-pair.saved_value_count :], tangent)
        for values in ((actual[0], *gradients), (out[0], *adjoints)):
            for value, reference in zip(values, (expected[0], *full), strict=True):
                if reference is None:
                    assert value is None
                    continue
                relative = (
                    value.float() - reference.float()
                ).norm() / reference.float().norm().clamp_min(1e-8)
                assert relative < 0.02, float(relative)


def test_chunked_save_regenerates_shared_gate_up_in_expert_order():
    from mlops.lora.experts import expert_lora

    def region(*values):
        return expert_lora(
            *values,
            top_k=8,
            routing_mode="topk_then_softmax",
            scale=1,
            implementation="builtin",
        )[0]

    # The cost-based SAVE cut would keep the sorted gate/up result. Each
    # chunk has its own ordering, so this result cannot cross the boundary.
    def tensor(*shape, train=True):
        return torch.empty(*shape, dtype=torch.bfloat16, requires_grad=train)

    tokens = 131072
    with FakeTensorMode(allow_non_fake_inputs=True):
        inputs = (
            tensor(1, tokens, 2048),
            tensor(1, tokens, 2048),
            tensor(256, 2048, train=False),
            tensor(256, 1024, 2048, train=False),
            tensor(256, 2048, 512, train=False),
            tensor(1, 64, 2048),
            tensor(256, 1024, 32),
            tensor(256, 32, 512),
            tensor(1, 2048, 32),
        )
        pair = capture_graph_pair(
            make_fx(region)(*inputs),
            inputs,
            original_output=region(*inputs),
            retention=retention("cost-attention", chunked=True).save,
        )
        axis = ChunkAxis(1)
        config = AxisChunks(8192, {0: axis, 1: axis}, rules=operator_chunk_rules(1))
        forward = chunk_artifact(
            pair.forward, (axis, axis, *(None,) * 7), tokens, config
        )
        saved = forward.chunking.outputs[-pair.saved_value_count :]
        chunk_artifact(pair.backward, (*saved, axis), tokens, config)
    assert "mlops.lora_shared_gate_up.default" in pair.retention.regenerated_operators
    assert "mlops.lora_route.default" not in pair.backward.operator_targets


@pytest.mark.cuda
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mode", ["topk_then_softmax", "sigmoid_noaux_tc"])
@pytest.mark.parametrize("distribution", ["random", "single_pair"])
@pytest.mark.parametrize("shared_outer", [False, True])
@pytest.mark.parametrize("variant", ["save", "recompute"])
def test_routed_rows_restore_order_and_accumulate_statistics_and_gradients(
    batch, mode, distribution, shared_outer, variant
):
    if not torch.cuda.is_available():
        pytest.skip("requires device provider kernels")
    from mlops.dispatch import deterministic_kernels
    from mlops.lora.experts import expert_lora

    generator = torch.Generator(device="cuda").manual_seed(731)
    rows, width, experts, hidden, rank = 37, 64, 8, 64, 8

    def draw(*shape, dtype=torch.bfloat16, train=True):
        value = torch.randn(*shape, generator=generator, device="cuda")
        return (value * shape[-1] ** -0.5).to(dtype).requires_grad_(train)

    inputs = (
        draw(batch, rows, width),
        draw(batch, rows, width),
        draw(experts, width, dtype=torch.float32),
        draw(experts, 2 * hidden, width, train=False),
        draw(experts, width, hidden, train=False),
        draw(
            1 if shared_outer else experts,
            2 * rank if shared_outer else rank,
            width,
            dtype=torch.float32,
        ),
        draw(experts, 2 * hidden, rank, dtype=torch.float32),
        draw(experts, rank, hidden, dtype=torch.float32),
        draw(1 if shared_outer else experts, width, rank, dtype=torch.float32),
    )
    if distribution == "single_pair":
        with torch.no_grad():
            inputs[0].abs_().add_(0.25)
            inputs[2].fill_(-0.05)
            inputs[2][0].fill_(0.05)
            inputs[2][1].fill_(0.025)

    def region(*values):
        output, _auxiliary, counts, probability_sum = expert_lora(
            *values,
            top_k=2,
            routing_mode=mode,
            scale=0.5,
            implementation="builtin",
        )
        # Nonlinear balancing consumes these complete statistics in its own
        # stage. Local sort indices and offsets never cross this boundary.
        return output, counts, probability_sum

    with deterministic_kernels(True):
        pair = capture_graph_pair(
            make_fx(region)(*inputs),
            inputs,
            original_output=region(*inputs),
            memory_budget=1.0 if variant == "save" else 0.0,
            retention=retention("cost-attention", chunked=True).variant(variant),
        )
        config = AxisChunks(11, {0: 1, 1: 1}, rules=operator_chunk_rules(batch))
        forward = chunk_artifact(
            pair.forward, (ChunkAxis(1), ChunkAxis(1), *(None,) * 7), rows, config
        )
        with torch.no_grad():
            expected = pair.forward.graph_module(*inputs)
            actual = executable(forward)(*inputs)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            if distribution == "single_pair":
                assert torch.count_nonzero(actual[1][..., 2:]) == 0
            torch.testing.assert_close(actual[2], expected[2], rtol=2e-6, atol=2e-6)
            saved = forward.chunking.outputs[-pair.saved_value_count :]
            backward = chunk_artifact(
                pair.backward, (*saved, ChunkAxis(1), None), rows, config
            )
            tangents = torch.randn_like(expected[0]), torch.randn_like(expected[2])
            full = pair.backward.graph_module(
                *expected[-pair.saved_value_count :], *tangents
            )
            gradients = executable(backward)(
                *actual[-pair.saved_value_count :], *tangents
            )
            if distribution == "single_pair":
                for gradient in gradients[5:]:
                    assert torch.count_nonzero(gradient[2:]) == 0
        for value, reference in zip(
            (actual[0], *gradients), (expected[0], *full), strict=True
        ):
            if reference is None:
                assert value is None
                continue
            assert torch.isfinite(value).all()
            relative = (
                value.float() - reference.float()
            ).norm() / reference.float().norm().clamp_min(1e-8)
            assert relative < 0.02, float(relative)


@pytest.mark.cuda
def test_operator_destinations_restore_shared_views_and_sibling_statistics():
    import importlib

    from localmotion.build.common import compile_artifacts
    from localmotion.pytorch.executable import restore_executable

    for name in (
        "lora.linear",
        "providers.builtin.qwen4_streams",
        "providers.builtin.grouped_rms_norm",
        "providers.fla.hybrid",
    ):
        importlib.import_module(f"mlops.{name}")

    def region(x, gate, branch, inner, weight, gain):
        z = torch.ops.mlops.qwen4_stream_inject(x, branch, gate)
        norm, rstd = torch.ops.mlops.grouped_rms_norm_fwd(z, gain, 1e-6, True, None)
        projected = torch.ops.mlops.lora_split_projection_add(
            branch, inner, weight, 0.75, [128, 128]
        )
        l2, inv = torch.ops.mlops.l2_norm_fla_fwd(norm[:, :2, :], 1e-6)
        return z, norm, rstd, projected[:, 64:192], projected, l2, inv

    inputs = tuple(
        torch.randn(s, device="cuda", dtype=torch.bfloat16)
        for s in ((41, 4, 256), (41, 4), (41, 256), (41, 16), (256, 8), (4, 256))
    )
    base = GraphArtifact.capture(
        kind="forward", graph_module=make_fx(region)(*inputs), example_inputs=inputs
    )
    task = chunk_artifact(
        base,
        (ChunkAxis(0),) * 4 + (None, None),
        41,
        AxisChunks(16, {i: 0 for i in range(4)}, rules=operator_chunk_rules()),
    )
    assert task.chunking.identity["destination_leaves"] == [0, 1, 4, 5]
    code = compile_artifacts([task], inputs[0].device)[task.compatibility_digest]
    op = restore_executable(
        code.payload,
        dependencies=code.dependencies,
        numerical_contracts=code.numerical_contracts,
    )
    for fn in (executable(task), op):
        result = fn(*inputs)
        torch.testing.assert_close(
            result, region(*inputs), atol=0, rtol=0, check_stride=True
        )
        assert result[3].data_ptr() == result[4][:, 64:].data_ptr()
