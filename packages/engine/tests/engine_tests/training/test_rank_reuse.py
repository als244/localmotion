"""Rank-local sample materialization for single-device Build."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from engine_tests.fixtures.component_operations import components
from localmotion.pytorch.control_samples import encode_sample
from localmotion.training.components import ModelBuild, ObjectiveComponent
from localmotion.training.preparation.capture.rank_reuse import _rebind_task_inputs


def test_rank_independence_requires_boolean_opt_in():
    model = ModelBuild({})
    assert not model.rank_independent_capture
    assert "rank_independent_capture" not in model.to_dict()
    with pytest.raises(TypeError, match="rank_independent_capture"):
        replace(model, rank_independent_capture=1)
    objective = components()[1].component
    assert isinstance(objective, ObjectiveComponent)
    assert not objective.rank_independent_capture
    with pytest.raises(TypeError, match="rank_independent_capture"):
        replace(objective, rank_independent_capture="yes")


def _example(value, source="input_6"):
    # The root index includes model inputs. The user leaf index does not.
    root = {"kind": "USER_INPUT", "root_index": 6, "user_leaf": 1}
    prior = encode_sample(torch.zeros_like(value))
    sample = {"role": "control", "source": source, **prior}
    geometry = {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "storage_offset": value.storage_offset(),
    }
    task = {
        "provenance": [
            sample,
            {"role": "constant", "source": "c", "value": 23},
            {"role": "control", "source": "forward_output_1"},
        ],
        "tensor_geometry": [geometry, {}, {}],
    }
    program = SimpleNamespace(
        bindings={"root_sources": [root], "task_inputs": {"t": task, "collective": {}}}
    )
    template = SimpleNamespace(
        binding=SimpleNamespace(
            arguments=lambda example: ({"rows": torch.ones(1)}, {"target": value}, {})
        )
    )
    return program, template


@pytest.mark.parametrize("size", [3, 131073])
def test_rebind_preserves_authentic_sample_encoding_and_constants(size):
    value = torch.arange(size, dtype=torch.int64)
    program, template = _example(value)
    tasks = _rebind_task_inputs(program, template, None)
    old = program.bindings["task_inputs"]["t"]["provenance"]
    new = tasks["t"]["provenance"]
    assert new[0] == {"role": "control", "source": "input_6", **encode_sample(value)}
    assert old[0] != new[0] and old[1:] == new[1:]
    assert tasks["collective"] == {}


def test_rebind_declines_derived_controls_and_saved_views():
    value = torch.arange(4)
    program, template = _example(value, source="stage_0001.output_0000")
    assert _rebind_task_inputs(program, template, None) is None
    program, template = _example(value)
    program.bindings["task_inputs"]["t"]["tensor_geometry"][0]["storage_offset"] = 1
    assert _rebind_task_inputs(program, template, None) is None
