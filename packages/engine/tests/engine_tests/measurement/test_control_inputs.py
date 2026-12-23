"""Saved measurement controls retain real values without embedding model weights."""

import json
from types import SimpleNamespace

import pytest
import torch

from localmotion.build.metadata import _input_source
from localmotion.errors import CaptureError
from localmotion.measurement.session import MeasurementSession
from localmotion.pytorch.capture.artifacts import TaskInputProvenance
from localmotion.pytorch.control_inputs import ControlInputs
from localmotion.pytorch.task_inputs import _initialize, prepare_inputs
from localmotion.schema import TASK_FORM_KEY
from localmotion.task.inputs import TaskInputRole


@pytest.mark.cuda
def test_control_replay_runs_on_the_producer_lane_and_restores_the_caller():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    caller, producer = torch.cuda.Stream(), torch.cuda.Stream()

    def produce(values):
        assert torch.cuda.current_stream() == producer
        return values.cumsum(0)

    session = SimpleNamespace(
        device=caller.device,
        streams={"routing": producer},
        function={"routing": produce}.__getitem__,
    )
    with torch.cuda.stream(caller):
        values = torch.arange(1024, device=caller.device)
        offsets = MeasurementSession._replay_control(session, "routing", (values,))
        assert torch.cuda.current_stream() == caller
        torch.testing.assert_close(offsets.cpu(), torch.arange(1024).cumsum(0))


def test_long_control_sequence_survives_portable_metadata():
    positions = torch.arange(32768, dtype=torch.int64).reshape(2, 16384) % 8192
    source = _input_source(
        TaskInputProvenance(
            TaskInputRole.CONTROL, "positions", representative_value=positions
        )
    )
    restored = torch.empty_like(positions)
    _initialize(restored, json.loads(json.dumps(source)))
    torch.testing.assert_close(restored, positions, rtol=0, atol=0)


def test_large_controls_preserve_authentic_values_in_portable_metadata():
    positions = torch.arange((1 << 20) // 8 + 1)
    source = _input_source(
        TaskInputProvenance(
            TaskInputRole.CONTROL, "positions", representative_value=positions
        )
    )
    restored = torch.empty_like(positions)
    _initialize(restored, json.loads(json.dumps(source)))
    torch.testing.assert_close(restored, positions, rtol=0, atol=0)


def test_parameter_values_are_not_embedded_in_program():
    source = _input_source(
        TaskInputProvenance(
            TaskInputRole.PARAMETER, "weight", representative_value=torch.ones(8)
        )
    )
    assert "value" not in source


@pytest.mark.parametrize("shape", [(0, 2), (2, 0, 3), ()])
def test_empty_and_scalar_controls_keep_their_captured_shape(shape):
    original = torch.zeros(shape, dtype=torch.int64)
    source = _input_source(
        TaskInputProvenance(
            TaskInputRole.CONTROL,
            "chunks",
            representative_value=original,
        )
    )
    restored = torch.empty_like(original)
    _initialize(restored, json.loads(json.dumps(source)))
    torch.testing.assert_close(restored, original)


def test_proven_numeric_statistics_use_recorded_generation_policy():
    source = _input_source(TaskInputProvenance(TaskInputRole.STATISTIC, "counts"))
    assert source["role"] == "statistic" and "value" not in source
    value = torch.empty(8, dtype=torch.int64)
    _initialize(value, source)
    assert torch.equal(value, torch.ones_like(value))


def test_missing_root_control_cannot_be_derived_from_its_passthrough():
    slot = {"leaf_index": 0, "object_id": "positions"}
    component = {TASK_FORM_KEY: "identity", "inputs": [slot], "outputs": [slot]}
    description = {
        "count": 1,
        "tensor_positions": [0],
        "tensor_aliases": [0],
        "tensor_geometry": [
            {
                "shape": [3],
                "stride": [1],
                "storage_offset": 0,
                "dtype": "torch.int64",
                "device_type": "cpu",
            }
        ],
        "provenance": [{"role": "control", "source": "positions"}],
        "static_values": [],
    }
    program = SimpleNamespace(
        bindings={
            "training_templates": [[[{"forward": component, "backward": {}}]]],
            "task_inputs": {"identity": description},
        }
    )
    controls = ControlInputs(program, torch.device("cpu"))
    with pytest.raises(CaptureError, match="positions needs caller-supplied values"):
        controls.prepare(component, lambda *_: pytest.fail("must not replay an alias"))


@pytest.mark.parametrize(
    ("role", "name"),
    [
        ("parameter", "model.layers.1.mlp.gate.bias"),
        ("buffer", "model.layers.1.mlp.e_score_correction_bias"),
        ("parameter", "bias"),
    ],
)
def test_bias_parameters_and_buffers_initialize_to_zero(role, name):
    value = torch.full((128,), 7.0, dtype=torch.float32)
    _initialize(value, {"role": role, "source": name}, seed=3)
    assert torch.equal(value, torch.zeros_like(value))


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.1.mlp.w13_amax",
        "model.layers.1.mlp.w13_outer_scale_denominator",
        "model.layers.1.scale",
    ],
)
def test_scale_and_denominator_parameters_initialize_to_positive_one(name):
    value = torch.zeros(16, dtype=torch.float32)
    _initialize(value, {"role": "parameter", "source": name}, seed=5)
    assert torch.equal(value, torch.ones_like(value))


def test_packed_uint8_and_fp8_parameters_initialize_to_finite_nonzero_values():
    packed = torch.zeros((4, 8), dtype=torch.uint8)
    _initialize(
        packed, {"role": "parameter", "source": "model.layers.0.mlp.w13"}, seed=1
    )
    assert int(packed.min()) >= 0x79 and int(packed.max()) < 0x80

    non_param = torch.full((4, 8), 9, dtype=torch.uint8)
    _initialize(non_param, {"role": "activation", "source": "mask"}, seed=1)
    assert torch.equal(non_param, torch.zeros_like(non_param))

    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # Test both contiguous and non-contiguous FP8 targets.
        base = torch.zeros((4, 6), dtype=dtype)
        for target in (base, base.T):
            _initialize(
                target,
                {"role": "parameter", "source": "model.layers.20.mlp.w13"},
                seed=2,
            )
            as_float = target.float()
            assert torch.isfinite(as_float).all()
            assert float(as_float.min()) >= 0.5
            assert float(as_float.max()) <= 2.0


def test_prepare_inputs_uses_distinct_deterministic_seeds_per_position():
    geom = {
        "shape": [16],
        "stride": [1],
        "storage_offset": 0,
        "dtype": "torch.float32",
        "device_type": "cpu",
    }
    program = SimpleNamespace(
        bindings={
            "task_inputs": {
                "k": {
                    "count": 2,
                    "tensor_positions": [0, 1],
                    "tensor_aliases": [0, 1],
                    "tensor_geometry": [geom, geom],
                    "provenance": [
                        {"role": "activation", "source": "x"},
                        {"role": "parameter", "source": "w"},
                    ],
                    "static_values": [],
                }
            }
        }
    )
    a1, b1 = prepare_inputs(program, "k", torch.device("cpu"))
    a2, b2 = prepare_inputs(program, "k", torch.device("cpu"))
    assert torch.equal(a1, a2) and torch.equal(b1, b2)
    assert not torch.equal(a1, b1)
