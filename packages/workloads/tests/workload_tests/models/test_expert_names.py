"""Older state dicts load into the same logical expert weights under their new names."""

import pytest
import torch

from localmotion_workloads.models.catalog import build_on_meta


@pytest.mark.parametrize(
    ("preset", "path", "gate_up", "down"),
    [
        ("qwen3moe-tiny", "blocks.0.moe", "w13", "w2"),
        ("qwen35moe-tiny", "blocks.0.moe", "w13", "w2"),
        ("olmoe-tiny", "blocks.0.moe", "w13_experts", "w2_experts"),
        ("glm53-tiny", "layers.1.mlp", "w13", "w2"),
        ("glm53-flash-tiny", "layers.1.mlp", "w13", "w2"),
    ],
)
def test_load_legacy_expert_parameters(preset, path, gate_up, down):
    model = build_on_meta(preset, "mlops", dtype="bfloat16")
    module = model.get_submodule(path)
    state = module.state_dict()
    for index, (old, name) in enumerate(
        ((gate_up, "experts.gate_up_weight"), (down, "experts.down_weight")), start=1
    ):
        state[old] = torch.full_like(state.pop(name), index, device="cpu")
    module.load_state_dict(state, strict=True, assign=True)
    assert torch.all(module.experts.gate_up_weight == 1)
    assert torch.all(module.experts.down_weight == 2)
    assert gate_up not in module.state_dict() and down not in module.state_dict()
