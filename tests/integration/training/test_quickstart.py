"""Exercise the quickstart's batch and trace contract without a GPU or downloads."""

import sys
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples import quickstart


@pytest.mark.parametrize("steps", [1, 5])
def test_quickstart_uses_each_target_once_and_traces_the_last_step(steps, tmp_path):
    trace = Mock()
    report = tmp_path / "runtime.html"
    training = Mock()
    tokens = np.arange(steps * 16_384 + 1, dtype=np.int64)

    def submit(batch, *, optim, runtime_trace):
        result = SimpleNamespace(
            loss=12.0, execution_seconds=0.5, traces=[trace] if runtime_trace else []
        )
        future = Future()
        future.set_result(result)
        return future

    training.step.side_effect = submit
    quickstart.train(training, tokens, steps, 0.55, report)
    calls = training.step.call_args_list
    assert [call.kwargs["runtime_trace"] for call in calls] == [False] * (steps - 1) + [
        True
    ]
    for step, call in enumerate(calls):
        batch = call.args[0]
        assert len(batch) == 8
        for index, datum in enumerate(batch):
            start = (step * 8 + index) * 2048
            np.testing.assert_array_equal(
                datum.inputs["tokens"], tokens[start : start + 2048]
            )
            np.testing.assert_array_equal(
                datum.loss_inputs["target_tokens"], tokens[start + 1 : start + 2049]
            )
            np.testing.assert_array_equal(datum.loss_inputs["weights"], 1 / 16_384)
    trace.download_report.assert_called_once_with(report)


@pytest.mark.parametrize(
    "option", [("--steps", "0"), ("--device-gib", "-1"), ("--device-gib", "nan")]
)
def test_quickstart_rejects_invalid_settings_before_download(monkeypatch, option):
    monkeypatch.setattr(sys, "argv", ["quickstart", *option])
    monkeypatch.setattr(
        quickstart, "fineweb_tokens", lambda: pytest.fail("started download")
    )
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
