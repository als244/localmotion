"""Ordinary parameter names select backing, including aliases and repeated stages."""

import pytest
import torch

from localmotion import Parallelism, build_forward, build_forward_backward
from localmotion.build.mapped import model_placements
from localmotion.pytorch import IsolateOperations


def test_tied_names_agree_on_physical_storage():
    model = torch.nn.Module()
    model.first = torch.nn.Embedding(64, 8)
    model.second = model.first
    assert model_placements(model, {"second.weight": "host"}) == {
        "first.weight": "host",
        "second.weight": "host",
    }
    with pytest.raises(ValueError, match="backing must be host"):
        model_placements(model, {"first.weight": "unsupported"})
    with pytest.raises(ValueError, match="matches no registered tensor"):
        model_placements(model, {"missing.*": "host"})


def test_replicated_mapped_training_requires_host_gradient_reduction():
    model = torch.nn.Linear(8, 8, device="meta")
    with pytest.raises(ValueError, match="host gradient collective"):
        build_forward_backward(
            model,
            objective=lambda m, x: m(x).sum(),
            example_args=(torch.zeros(1, 8),),
            parallelism=Parallelism.dp(num_replicas=2),
            mapped_parameters={"weight": "host"},
        )


@pytest.mark.cuda
def test_same_linear_stage_has_distinct_device_and_host_measurement_forms():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
    program = build_forward(
        model,
        example_args=(torch.randn(3, 16),),
        mapped_parameters={"0.weight": "host"},
        partition=IsolateOperations(("aten.linear.default",), base="whole"),
    )
    keys = {t.measurement_id for t in program.tasks if t.requires_entrypoint}
    assert len(keys) >= 2
    assert any(program.bindings["task_inputs"][k].get("mapped_inputs") for k in keys)
    assert any(
        not program.bindings["task_inputs"][k].get("mapped_inputs") for k in keys
    )
