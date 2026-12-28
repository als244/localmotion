"""A display observes compute futures, without changing submission or timing."""

import gc
import io
import weakref
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from localmotion_client import Datum
from localmotion_client import display as module
from localmotion_client.display import BatchStatistics, CommandTable
from localmotion_client.protocol.requests import RequestIdentity
from localmotion_client.protocol.results import OperationResult
from localmotion_client.results import OperationFuture, TrainingResult
from localmotion_client.text.statistics import text_batch_statistics


def future(name):
    return OperationFuture(RequestIdentity(name, "run", 1, "writer", 1, "server"))


def result(pending, operation, *, loss=None, seconds=2, metrics=None):
    return TrainingResult(
        OperationResult(
            pending.identity,
            operation,
            "history",
            "completed",
            1,
            loss=loss,
            metrics=metrics or {},
            execution_seconds=seconds,
            grad_scale=1 if operation in ("step", "optim_step") else None,
        ),
        SimpleNamespace(),
    )


def test_all_compute_commands_show_pending_facts_and_server_only_times(monkeypatch):
    times = iter(
        datetime(2026, 11, 17, 1, 2, second, tzinfo=UTC) for second in range(8)
    )
    monkeypatch.setattr(module, "datetime", SimpleNamespace(now=lambda: next(times)))
    stream = io.StringIO()
    table = CommandTable(stream=stream, show_supervised=True, show_pending=True)
    batch = BatchStatistics.from_lengths([2, 8], supervised=[1, 3])
    futures = []
    for operation in ("step", "forward_backward", "optim_step", "forward"):
        pending = future(operation)
        assert (
            table.track(
                operation,
                pending,
                batch=None if operation == "optim_step" else batch,
                planned_seconds=1.5,
            )
            is pending
        )
        futures.append((operation, pending))
    initial = stream.getvalue()
    assert "Supervised" in initial
    assert initial.count("pending") == 4 and "Sequence lengths" in initial
    assert initial.splitlines()[-1].split()[-6:] == ["10", "4", "2", "2", "5", "8"]
    assert all(not pending.done() for _, pending in futures)
    for operation, pending in reversed(futures):
        loss = None if operation in ("forward", "optim_step") else 1.25
        pending._set_result(result(pending, operation, loss=loss))
    output = stream.getvalue()
    assert output.count("done") == 4 and output.count("2.00s") == 4
    assert output.count("1.2500") == 2
    lines = [line for line in output.splitlines() if "done" in line]
    assert all("5" in line.split() for line in lines if "optim_step" not in line)
    optimizer = next(line for line in lines if "optim_step" in line)
    assert optimizer.split()[-5:] == ["—"] * 5


def test_completed_future_forward_loss_failure_and_broken_stream():
    stream = io.StringIO()
    table = CommandTable(stream=stream)
    pending = future("forward")
    value = result(pending, "forward", loss=0.75)
    pending._set_result(value)
    assert table.track("forward", pending).result() is value
    assert "Supervised" not in stream.getvalue()
    assert "0.7500" in stream.getvalue()
    failed = future("failed")
    table.track("optim_step", failed)
    failure = RuntimeError("do not retry")
    failed._set_exception(failure)
    assert "failed" in stream.getvalue() and failed.exception() is failure
    stream.close()
    last = future("closed-output")
    assert table.track("step", last) is last
    last._set_result(result(last, "step", loss=1))
    assert table.error is not None and last.result().loss == 1


def test_interactive_rows_are_bounded_and_do_not_keep_results(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr(module, "get_terminal_size", lambda **_: (220, 20))
    table = CommandTable(stream=stream, max_rows=3)
    for index in range(10):
        pending = future(str(index))
        table.track("step", pending)
        value = result(pending, "step", loss=index / 10)
        reference = weakref.ref(value)
        pending._set_result(value)
        del pending, value
    gc.collect()
    assert reference() is None and len(table._rows) == 3
    assert "Supervised" not in stream.getvalue()
    assert [row.call for row in table._rows] == [8, 9, 10]
    assert "\x1b[" in stream.getvalue()
    # Resize before completing the next command; repaint uses the new width.
    monkeypatch.setattr(module, "get_terminal_size", lambda **_: (110, 20))
    pending = future("last")
    table.track("forward", pending)
    assert table.error is None


def test_statistics_count_shifted_real_tokens_and_unmasked_targets_without_retaining():
    tokens = np.arange(8)
    reference = weakref.ref(tokens)
    summary = text_batch_statistics(
        [
            Datum(
                {"tokens": tokens},
                {"target_tokens": tokens, "loss_mask": tokens % 2 == 0},
            ),
            Datum({"tokens": [1, 2]}, {"target_tokens": [2, 3]}),
        ]
    )
    del tokens
    assert reference() is None
    assert summary.lengths.total == 10 and summary.lengths.summary() == "2/8 5/5"
    assert summary.supervised.total == 6
    assert text_batch_statistics([Datum({"tokens": [1, 2]})]).supervised is None


@pytest.mark.parametrize(
    "lengths,supervised", [([], None), ([1], [2]), ([1, 2], [1]), ([-1], None)]
)
def test_invalid_lengths_are_not_reported_as_batch_facts(lengths, supervised):
    with pytest.raises(ValueError):
        BatchStatistics.from_lengths(lengths, supervised=supervised)


def test_extras_in_completion_order_omit_pending_and_reject_invalid_cells():
    stream = io.StringIO()
    table = CommandTable(stream=stream, extra_columns=("LR", "Fold"))
    first, second = future("first"), future("second")
    table.track("step", first, extras={"LR": 0.125})
    table.track("step", second, extras={"Fold": "abc"})
    assert not stream.getvalue()
    second._set_exception(RuntimeError("failed"))
    first._set_result(result(first, "step"))
    failed, done = stream.getvalue().splitlines()[-2:]
    assert "failed" in failed and failed.split()[-2:] == ["—", "abc"]
    assert "done" in done and done.split()[-2:] == ["0.125", "—"]
    for extras in ({"Missing": 1}, {"LR": "escape\nline"}):
        with pytest.raises(ValueError):
            table.track("step", first, extras=extras)
    with pytest.raises(ValueError):
        CommandTable(extra_columns=("Loss",))


@pytest.mark.parametrize(
    "invalid", [True, False, float("inf"), -float("inf"), float("nan")]
)
def test_invalid_extra_numbers_rejected_before_tracking(invalid):
    stream = io.StringIO()
    table = CommandTable(stream=stream, extra_columns=("LR",), show_pending=True)
    pending = future("first")
    with pytest.raises(ValueError, match="finite number"):
        table.track("step", pending, extras={"LR": invalid})
    pending._set_result(result(pending, "step"))
    assert not stream.getvalue()


def test_metric_columns_follow_results_without_retaining_them():
    stream = io.StringIO()
    columns = {
        "Correct": "top1_correct",
        "Tokens": "valid_tokens",
        "CE": "hard.loss_sum",
    }
    table = CommandTable(
        stream=stream, extra_columns=("LR",), metric_columns=columns, show_pending=True
    )
    columns.clear()
    first, second = future("first"), future("second")
    table.track("forward", first)
    table.track("step", second, extras={"LR": 0.1})
    assert stream.getvalue().splitlines()[-1].split()[-4:] == ["0.1", "—", "—", "—"]
    second._set_result(
        result(second, "step", metrics={"hard.loss_sum": 0.12345678912345})
    )
    value = result(first, "forward", metrics={"top1_correct": 7, "valid_tokens": 9})
    ref = weakref.ref(value)
    first._set_result(value)
    del first, value
    gc.collect()
    assert ref() is None
    step, forward = stream.getvalue().splitlines()[-2:]
    assert step.split()[-4:] == ["0.1", "—", "—", "0.123457"]
    assert forward.split()[-4:] == ["—", "7", "9", "—"]
    failed = future("failed")
    failed._set_exception(RuntimeError("failed"))
    table.track("forward", failed)
    assert stream.getvalue().splitlines()[-1].split()[-4:] == ["—"] * 4


def test_metric_columns_validate_titles_and_keys():
    with pytest.raises(ValueError, match="unique"):
        CommandTable(extra_columns=("CE",), metric_columns={"CE": "hard.loss_sum"})
    with pytest.raises(ValueError, match="unique"):
        CommandTable(metric_columns={"Loss": "loss_sum"})
    with pytest.raises(ValueError, match="metric name"):
        CommandTable(metric_columns={"CE": ""})
    with pytest.raises(TypeError, match="mapping"):
        CommandTable(metric_columns=("CE",))
