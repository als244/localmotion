"""One optimizer setting reaches ordinary and provider gradient storage."""

import pytest

from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import (
    BatchConfig,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    Weights,
)
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.preparation import BuildCandidates


@pytest.mark.parametrize(
    "family", ["llama3", "qwen3", "qwen3moe", "qwen35", "qwen35moe", "olmoe"]
)
@pytest.mark.parametrize("dtype", [None, "float32", "parameter"])
def test_optimizer_gradient_precision_reaches_model_build_and_provider(family, dtype):
    registry = load_registry(["localmotion-workloads"])
    setup = resolve_training(
        registry,
        model=Model(family, initialize=Weights.random(seed=0)),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw", precision={} if dtype is None else {"gradient_dtype": dtype}
        ),
        global_batch=BatchConfig(
            limits={"token_capacity": 16, "max_sequence_length": 8, "max_sequences": 8}
        ),
        memory=Memory(1, 1),
    )
    selected = "bfloat16" if dtype is None else dtype
    assert setup.optimizer.gradient_dtype == selected
    assert not setup.config.model.precision  # No second caller setting.
    for template in capture_inventory(prepare_layouts(setup)).templates.values():
        assert template.model_build.grad_dtype == (
            None if selected == "parameter" else selected
        )
        provider_dtype = "bfloat16" if selected == "parameter" else selected
        assert template.model_build.config["grad_dtype"] == provider_dtype
        import torch
        from mlops.dispatch import weight_gradient_dtype

        before = weight_gradient_dtype()
        with setup.model.capture_context(template.model_build):
            assert weight_gradient_dtype() == getattr(torch, provider_dtype)
        assert weight_gradient_dtype() == before


@pytest.mark.parametrize("dtype", [None, "float32"])
def test_lora_gradient_precision_is_shared_by_dp_and_ep(dtype):
    import torch
    from mlops.dispatch import weight_gradient_dtype

    registry = load_registry(["localmotion-workloads"])
    expected = dtype or "bfloat16"
    ep = expert_parallel(
        2,
        experts=[
            "blocks.*.moe.experts.*_weight",
            "blocks.*.moe.experts.lora_gate_up_b",
            "blocks.*.moe.experts.lora_down_a",
        ],
    )
    for layout in (data_parallel(2), ep):
        setup = resolve_training(
            registry,
            model=Model(
                "qwen4moe",
                initialize=Weights.random(seed=0),
                lora=LoRA(rank=32, alpha=32),
            ),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer(
                "adamw", precision={} if dtype is None else {"gradient_dtype": dtype}
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 32,
                    "max_sequence_length": 16,
                    "max_sequences": 2,
                }
            ),
            memory=Memory(1, 1),
            build_candidates=BuildCandidates(
                parallelism=[layout], microbatch_sizes=[16]
            ),
        )
        for template in capture_inventory(prepare_layouts(setup)).templates.values():
            build = template.model_build
            assert build.grad_dtype == setup.optimizer.gradient_dtype == expected
            with setup.model.capture_context(build):
                assert weight_gradient_dtype() == getattr(torch, expected)
            if layout is ep:
                runtimes = build.config["expert_options"]["runtimes"]
                assert {r["lora"]["gradient_dtype"] for r in runtimes.values()} == {
                    expected
                }
