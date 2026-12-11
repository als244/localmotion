"""Catalog, server and engine expose the same unsharded parameter inventory."""

from dataclasses import replace

import pytest

from localmotion import parameter_summary
from localmotion.server import Allocation, BearerTokens, Server
from localmotion_client import LoRA, Objective, Optimizer, ServiceClient, TrainingSetup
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
    "layout,options,scalars,tensors",
    [
        ("per_expert", {}, 234_004_480, 360),
        ("shared_outer", {}, 67_215_360, 360),
        (
            "shared_outer",
            dict(shared_experts=True, split_projections=True),
            69_181_440,
            520,
        ),
        ("none", {}, 3_317_760, 200),
    ],
)
def test_qwen4_adapter_inventory_counts_scalars_and_packed_tensors(
    layout, options, scalars, tensors
):
    from localmotion_client import Model

    workload = TrainingSetup(
        model=Model(
            "qwen4moe",
            config={"preset": "35b-a3b"},
            lora=LoRA(rank=4, alpha=32, routed_experts=layout, **options),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
    )
    summary = parameter_summary(workload)
    trainable = {p.name: tuple(p.shape) for p in summary.parameters if p.trainable}
    assert len(trainable) == tensors
    assert summary.trainable_parameters == scalars
    assert all("lora_" in name and ".router." not in name for name in trainable)
    if layout == "shared_outer":
        prefix = "blocks.0.moe.experts.lora_"
        assert trainable[prefix + "gate_up_a"] == (1, 8, 2048)
        assert trainable[prefix + "gate_up_b"] == (256, 1024, 4)
        assert trainable[prefix + "down_a"] == (256, 4, 512)
        assert trainable[prefix + "down_b"] == (1, 2048, 4)
