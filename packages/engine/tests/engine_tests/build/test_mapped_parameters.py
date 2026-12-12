"""Ordinary parameter names select backing, including aliases and repeated stages."""

import pytest
import torch

from localmotion import Parallelism, build_forward, build_forward_backward
from localmotion.build.mapped import model_placements
from localmotion.pytorch import IsolateOperations


@pytest.mark.parametrize("placement", ["host", "ssd"])
def test_tied_names_agree_on_physical_storage(placement):
    model = torch.nn.Module()
    model.first = torch.nn.Embedding(64, 8)
    model.second = model.first
    assert model_placements(model, {"second.weight": placement}) == {
        "first.weight": placement,
        "second.weight": placement,
    }
    with pytest.raises(ValueError, match="placement must be host or ssd"):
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


def test_file_cache_selectors_respect_ties_and_frozen_state():
    from localmotion.build.mapped import file_caches
    from localmotion_client.preparation import BuildOptions

    model = torch.nn.Module()
    model.first = torch.nn.Embedding(64, 8, device="meta")
    model.second = model.first
    opts = BuildOptions(
        mapped_parameters={"second.weight": "ssd"},
        ssd_cache_rows={"first.weight": 5},
    )
    assert BuildOptions.from_dict(opts.to_dict()) == opts
    with pytest.raises(ValueError, match="positive row capacities"):
        BuildOptions(ssd_cache_rows={"*": True})
    with pytest.raises(ValueError, match=r"frozen table.*host"):
        build_forward(model, example_args=(), **opts.to_dict())
    model.requires_grad_(False)
    placements = model_placements(model, {"second.weight": "ssd"})
    caches = file_caches(model, placements, {"first.weight": 5})
    assert caches["second.weight"] == caches["first.weight"]
    assert caches["second.weight"].nbytes == 5 * (8 * 4 + 8)
    with pytest.raises(ValueError, match="requires SSD placement"):
        file_caches(model, {"first.weight": "host"}, {"first.weight": 5})
    with pytest.raises(ValueError, match="conflicting"):
        file_caches(model, placements, {"first.weight": 5, "second.weight": 7})


@pytest.mark.cuda
def test_file_cache_rejects_non_lookup_use():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = torch.nn.Linear(8, 8, device="meta").requires_grad_(False)
    with pytest.raises(ValueError, match="row lookups only"):
        build_forward(
            model,
            example_args=(torch.zeros(1, 8),),
            mapped_parameters={"weight": "ssd"},
        )
