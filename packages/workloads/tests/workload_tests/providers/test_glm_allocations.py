"""Public GLM builds cover the Hopper calls observed in DP8 and CP2 captures."""

import pytest

from engine_tests.training.test_allocation_coverage import compiler_fixture
from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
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

# Keep the calls observed on GLM H100 workloads, including contextual KDA,
# independent of the declaration table so a removed/renamed rule fails on CPU.
HOPPER_CALLS = (
    "torch.ops.mlops.kimi_delta_attention_cula_sm90_native_fwd.default",
    "torch.ops.mlops.kimi_delta_attention_cula_sm90_native_bwd.default",
    "torch.ops.mlops.kimi_delta_attention_context_fwd.default",
    "torch.ops.mlops.kimi_delta_attention_context_bwd.default",
    "torch.ops.mlops.mhc_sinkhorn_tilekernels.default",
    "torch.ops.mlops.mhc_sinkhorn_tilekernels_backward.default",
    "torch.ops.mlops.mhc_post_tilekernels.default",
    "torch.ops.mlops.mhc_post_tilekernels_backward.default",
)


@pytest.mark.parametrize("family", ["glm53", "glm53_flash"])
@pytest.mark.parametrize("implementation", ["mlops", "mlops_ep"])
def test_public_glm_hopper_allocation_coverage(family, implementation):
    parallelism = (
        expert_parallel(
            8,
            experts=[
                "layers.*.mlp.experts.*_weight",
                "layers.*.mlp.experts.lora_gate_up_b",
                "layers.*.mlp.experts.lora_down_a",
            ],
        )
        if implementation == "mlops_ep"
        else data_parallel(8, min_shard_bytes=0)
    )
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=Model(
            family,
            implementation=implementation,
            config={
                "preset": "tiny",
                "architecture": {
                    "hidden_size": 128,
                    "num_local_experts": 8,
                    "expert_storage": "fp8_block",
                },
            },
            lora=LoRA(16),
            initialize=Weights.random(seed=17),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        memory=Memory(1, 1),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 256,
                "max_sequence_length": 32,
                "max_sequences": 64,
            }
        ),
        build_candidates=BuildCandidates(
            parallelism=[parallelism], microbatch_sizes=[32]
        ),
    )
    inventory = capture_inventory(prepare_layouts(setup))
    assert inventory.templates
    for template in inventory.templates.values():
        captured = compiler_fixture(template, opaque=HOPPER_CALLS)
        proof = allocation_coverage(template, captured)
        assert set(proof["tasks"]["update_impl"]["contracts"]) == set(HOPPER_CALLS)
        # The audited exact implementations do not certify a wrapper, a new
        # provider, or a data-dependent allocation merely sharing their prefix.
        for name in HOPPER_CALLS:
            with pytest.raises(ValueError, match="missing all-value"):
                allocation_coverage(
                    template, compiler_fixture(template, opaque=[name + "_wrapper"])
                )
