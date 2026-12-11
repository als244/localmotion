"""Catalog, server and engine expose the same unsharded parameter inventory."""

from dataclasses import replace

import pytest

from localmotion import parameter_summary
from localmotion.server import Allocation, BearerTokens, Server
from localmotion_client import (
    LoRA,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
    TrainingSetup,
)
from localmotion_client.transport.http import RemoteError
from workload_tests.components.test_moe_components import settings


def test_logical_experts_and_resolved_optimizer_are_layout_independent():
    model = settings("qwen3moe", dtype="bfloat16")
    workload = TrainingSetup(
        model=model,
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
    )
    summary = parameter_summary(workload)
    expert = parameter_summary(
        replace(workload, model=replace(model, implementation="mlops_ep"))
    )
    assert expert == summary
    assert summary.total_parameters == summary.trainable_parameters
    assert summary.compute_dtype == "bfloat16"
    assert summary.optimizer.precision["gradient_dtype"] == "bfloat16"
    assert "opt_state_dtype=bfloat16" in str(summary) and "lr=0.001" in str(summary)
    assert any(
        row.name.endswith("moe.experts.gate_up_weight") for row in summary.parameters
    )
    adapters = replace(workload, model=replace(model, lora=LoRA(rank=2)))
    rank_local = replace(adapters.model, implementation="mlops_ep")
    assert parameter_summary(replace(adapters, model=rank_local)) == parameter_summary(
        adapters
    )


def test_service_returns_same_summary_with_no_assigned_devices(tmp_path):
    model = settings("qwen35moe", dtype="bfloat16", lora=True)
    workload = TrainingSetup(model=model, objective=Objective("cross_entropy"))
    expected = parameter_summary(workload)
    token = "parameter-summary-test-" + "a" * 32
    with Server(
        allocation=Allocation.controller(),
        service_root=tmp_path,
        authentication=BearerTokens({token: "user"}),
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token=token
        ) as client:
            bad = replace(workload, model=replace(model, trainable=["unknown.weight"]))
            with pytest.raises(RemoteError, match="invalid_request"):
                client.parameter_summary(bad).result()
            actual = client.parameter_summary(workload).result()
    assert actual == expected
    assert actual.trainable_parameters and actual.frozen_parameters
    assert all("lora_" in row.name for row in actual.parameters if row.trainable)


@pytest.mark.parametrize(
    "options,scalars,tensors",
    [
        (
            dict(
                routed_experts="per_expert",
                shared_experts=False,
                split_projections=False,
            ),
            234_004_480,
            360,
        ),
        (dict(shared_experts=False, split_projections=False), 67_215_360, 360),
        ({}, 69_181_440, 520),
        (dict(routed_experts="none"), 5_283_840, 360),
    ],
)
def test_qwen4_adapter_inventory_counts_scalars_and_packed_tensors(
    options, scalars, tensors
):
    workload = TrainingSetup(
        model=Model(
            "qwen4moe",
            config={"preset": "35b-a3b"},
            lora=LoRA(rank=4, alpha=32, **options),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
    )
    summary = parameter_summary(workload)
    trainable = {p.name: tuple(p.shape) for p in summary.parameters if p.trainable}
    assert len(trainable) == tensors
    assert summary.trainable_parameters == scalars
    assert all("lora_" in name and ".router." not in name for name in trainable)
    if summary.lora.routed_experts == "shared_outer":
        prefix = "blocks.0.moe.experts.lora_"
        assert trainable[prefix + "gate_up_a"] == (1, 8, 2048)
        assert trainable[prefix + "gate_up_b"] == (256, 1024, 4)
        assert trainable[prefix + "down_a"] == (256, 4, 512)
        assert trainable[prefix + "down_b"] == (1, 2048, 4)
    if not options:
        assert trainable["blocks.0.mixer.w_qkvz.lora_a"] == (16, 2048)
        assert trainable["blocks.0.moe.shared.gate_up.lora_a"] == (8, 2048)
        assert "routed_experts=shared_outer" in str(summary)


@pytest.mark.parametrize(
    "family,preset,mlp,attention",
    [
        ("llama3", "8b", 1_769_472, 851_968),
        ("qwen3", "8b", 1_769_472, 958_464),
        ("qwen35", "9b", 1_572_864, 1_130_496),
        ("qwen35", "27b", 4_325_376, 2_965_504),
        ("qwen3moe", "30b-a3b", 14_450_688, 835_584),
        ("qwen3moe", "235b-a22b", 56_598_528, 3_176_448),
        ("qwen35moe", "35b-a3b", 16_281_600, 1_013_760),
        ("qwen35moe", "397b-a17b", 96_030_720, 2_841_600),
        ("qwen4moe", "35b-a3b", 16_281_600, 1_013_760),
        ("glm53", "published", 121_356_288, 2_920_320),
        ("glm53_flash", "published", 75_755_520, 2_009_088),
        ("inkling2_mini", "published", 10_782_720, 611_328),
    ],
)
def test_default_lora_matches_tinker_component_counts(family, preset, mlp, attention):
    """Per-rank counts from Tinker Cookbook 17b46ad9 with unembedding frozen."""
    rank = 32
    summary = parameter_summary(
        TrainingSetup(
            model=Model(family, config={"preset": preset}, lora=LoRA(rank)),
            objective=Objective("cross_entropy"),
        )
    )
    trainable = {p.name: p.numel for p in summary.parameters if p.trainable}
    assert all("lora_" in name and "lm_head" not in name for name in trainable)
    assert (
        sum(n for k, n in trainable.items() if ".mlp." in k or ".moe." in k)
        == rank * mlp
    )
    assert summary.trainable_parameters == rank * (attention + mlp)
    if family.startswith("glm"):
        assert not any("_b_proj." in name for name in trainable)
        assert "layers.3.mlp.shared_experts.up_proj.lora_a" in trainable
    if family == "inkling2_mini":
        assert "layers.0.attn.wr_du.lora_a" in trainable
        assert "layers.0.attn.gate_attn.lora_b" in trainable
