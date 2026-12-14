import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from engine_tests.build.test_training import Network, objective
from localmotion import (
    MeasurementOptions,
    Measurements,
    Program,
    TaskMeasurementCache,
    apply_measurements,
    measure_computation,
)
from localmotion.build import build_forward_backward, build_step
from localmotion.schema import TASK_FORM_KEY


@pytest.mark.cuda
@pytest.mark.fresh_process
def test_one_example_measures_replay_for_later_gradient_accumulation() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with torch.device("meta"):
        model = torch.nn.Linear(8, 8)
    program = build_forward_backward(
        model,
        objective=objective,
        example_args=(torch.empty(4, 8),),
        example_kwargs={"labels": torch.empty(4, 8)},
        num_examples=1,
    )
    accumulating = {
        form["backward"][TASK_FORM_KEY]
        for inventory in program.bindings["training_templates"]
        for stage in inventory
        for form in stage
        if form["accumulates"]
    }
    assert accumulating.difference(task.measurement_id for task in program.tasks)
    measurements = measure_computation(
        program, warmup_seconds=0.001, measure_seconds=0.002
    )
    for key in accumulating:
        assert measurements.tasks[key].metadata["backward_work"]["duration_ns"] > 0


@pytest.mark.cuda
@pytest.mark.parametrize("with_optimizer", [False, True])
@pytest.mark.fresh_process
def test_saved_training_program_measurement_without_runtime_pools(
    tmp_path, with_optimizer, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with torch.device("meta"):
        model = Network()
    args = {
        "objective": objective,
        "example_args": (torch.empty(4, 8),),
        "example_kwargs": {"labels": torch.empty(4, 8)},
        "num_examples": 2,
    }
    if with_optimizer:
        program = build_step(
            model,
            optimizer=torch.optim.AdamW(model.parameters(), foreach=False),
            **args,
        )
    else:
        program = build_forward_backward(model, **args)
    program.save(tmp_path / "program.lm")
    program = Program.load(tmp_path / "program.lm")
    before = program.digest
    timing = MeasurementOptions(
        conditioning_seconds=0.001,
        conditioning_max_samples=2,
        measurement_seconds=0.003,
        maximum_samples=5,
    )
    measurements = measure_computation(
        program,
        options=timing,
        cache=TaskMeasurementCache(tmp_path / "cache"),
    )
    assert set(measurements.tasks) == {
        item.measurement_key for item in program.task_definitions
    }
    assert program.digest == before
    assert measurements.metadata["measurement_options"] == timing.to_dict()
    assert torch.cuda.memory.get_allocator_backend() == "native"
    measurements.save(tmp_path / "measurements.lm")
    measurements = Measurements.load(tmp_path / "measurements.lm")
    assert measurements.fixed_device_bytes is not None
    assert measurements.metadata["external_headroom_bytes"] == 512 << 20
    assert measurements.fixed_device_bytes == (
        measurements.metadata["external_device_bytes"]
        + measurements.metadata["retained_device_bytes"]
        + measurements.metadata["external_headroom_bytes"]
    )
    measured = apply_measurements(program, measurements)
    assert not measured.estimated_memory
    eligible = {
        key
        for key, measurement in measurements.tasks.items()
        if key != "invocation_start"
        and not sum(measurement.metadata["warmup_persistent_bytes"])
    }
    from localmotion.measurement import session

    actual_measure = session.measure_task
    calls = []

    def count_measurements(*args, **kwargs):
        calls.append(True)
        return actual_measure(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(session, "measure_task", count_measurements)
        replay = measure_computation(
            program,
            options=timing,
            external_headroom_bytes=(512 << 20) + 4096,
            cache=TaskMeasurementCache(tmp_path / "cache"),
        )
    assert eligible and set(replay.metadata["task_cache"]["hits"]) == eligible
    assert len(calls) == len(replay.metadata["task_cache"]["misses"])
    assert replay.metadata["external_headroom_bytes"] == (512 << 20) + 4096
    assert replay.fixed_device_bytes == (
        replay.metadata["external_device_bytes"]
        + replay.metadata["retained_device_bytes"]
        + replay.metadata["external_headroom_bytes"]
    )
    assert not apply_measurements(program, replay).estimated_memory
    for key, measurement in measurements.tasks.items():
        if key != "invocation_start":
            assert measurement.duration_seconds > 0
            assert measurement.metadata["allocation_contract"]
            assert measurement.metadata["compiled_layout"]
            assert (
                sum(measurement.metadata["phase_timings_ns"].values())
                == (measurement.metadata["measurement_wall_ns"])
            )
            assert len(measurement.metadata["allocation_observation_timings_ns"]) == 4
            assert measurement.metadata["measurement_options"]["minimum_samples"] == 3
            assert measurement.metadata["conditioning"]["iterations"] <= 2
            assert 3 <= measurement.metadata["sampling"]["iterations"] <= 5
    subset = measure_computation(
        program, stages=[0], warmup_seconds=0, measure_seconds=0.001
    )
    assert 1 < len(subset.tasks) < len(measurements.tasks)
    planned = subprocess.run(
        [
            sys.executable,
            *(["-S"] if sys.flags.no_site else []),
            str(Path(__file__).with_name("_plan_saved.py")),
            str(tmp_path),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    assert planned.returncode == 0, planned.stdout + planned.stderr
    if not with_optimizer:
        environment = dict(os.environ)
        environment["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path / "fresh-inductor")
        environment["TRITON_CACHE_DIR"] = str(tmp_path / "fresh-triton")
        subprocess.run(
            [
                sys.executable,
                *(["-S"] if sys.flags.no_site else []),
                str(Path(__file__).with_name("_measure_saved.py")),
                str(tmp_path / "program.lm"),
                str(tmp_path / "worker-measurements.lm"),
            ],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        qualified = subprocess.run(
            [
                sys.executable,
                *(["-S"] if sys.flags.no_site else []),
                str(Path(__file__).with_name("_qualify_allocator.py")),
                str(tmp_path / "program.lm"),
                str(tmp_path / "measurements.lm"),
            ],
            capture_output=True,
            text=True,
        )
        assert qualified.returncode == 0, qualified.stdout + qualified.stderr
        assert "Qualified" in qualified.stdout
