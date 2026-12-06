"""Measure retains only the current input pair and publishes tensor-free records."""

import gc
import weakref

import pytest
import torch

from engine_tests.build.test_training import Network, objective
from localmotion import Measurements, Program, build_step, measure_computation
from localmotion.measurement.session import MeasurementSession
from localmotion.runtime.bootstrap import installed_runtime
from localmotion.schema import TASK_FORM_KEY


@pytest.mark.cuda
@pytest.mark.fresh_process
def test_pair_inputs_are_released_between_measurements_and_on_failure(
    tmp_path, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with torch.device("meta"):
        model = Network()
    program = build_step(
        model,
        optimizer=torch.optim.AdamW(model.parameters(), foreach=False),
        objective=objective,
        example_args=(torch.empty(4, 8),),
        example_kwargs={"labels": torch.empty(4, 8)},
        num_examples=2,
    )
    program.save(tmp_path / "program.lm")
    program = Program.load(tmp_path / "program.lm")
    references, completed = [], []
    pair, measure = MeasurementSession.pair, MeasurementSession.measure
    failing_key = None

    def released():
        assert all(reference() is None for reference in references)

    def track_measure(self, key, arguments):
        references.extend(
            weakref.ref(t) for t in arguments if isinstance(t, torch.Tensor)
        )
        if key == failing_key:
            raise RuntimeError("intentional backward measurement failure")
        return measure(self, key, arguments)

    def track_pair(self, job):
        released()
        count = len(references)
        pair(self, job)
        released()
        if len(references) > count:
            completed.append(job["stage"])

    monkeypatch.setattr(MeasurementSession, "measure", track_measure)
    monkeypatch.setattr(MeasurementSession, "pair", track_pair)
    options = dict(warmup_seconds=0.001, measure_seconds=0.002)
    for attempt in range(2):
        measurements = measure_computation(program, **options)
        released()
        assert len(set(completed)) > 1
        assert installed_runtime() is None
        assert torch.cuda.memory.get_allocator_backend() == "native"
        measurements.save(tmp_path / f"measurements-{attempt}.lm")
        assert (
            Measurements.load(tmp_path / f"measurements-{attempt}.lm").to_dict()
            == measurements.to_dict()
        )

    failing_key = program.bindings["training_templates"][0][0][0]["backward"][
        TASK_FORM_KEY
    ]

    def fail():
        with pytest.raises(RuntimeError, match="intentional backward"):
            measure_computation(program, **options)

    fail()
    # Exception tracebacks may retain frames until the caught exception is released.
    gc.collect()
    released()
