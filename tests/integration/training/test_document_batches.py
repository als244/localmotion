"""Variable-length pretraining keeps document targets and overlaps host preparation."""

import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.pretrain.qwen30b.execute import train
from examples.training.text_data import DocumentBatches, TokenBatches
from localmotion_client import BatchConfig
from localmotion_client.inputs.packing import PackingError
from localmotion_client.text import text_batch


def test_document_batches_keep_all_targets_when_whole_sequences_need_another_update(
    tmp_path, monkeypatch
):
    documents = [[1, 2], [3, 4, 5, 6, 7], [8], [9, 10]]
    tokens = [token for doc in documents for token in [*doc, 99]]
    np.array(tokens, dtype=np.uint32).tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 100, "eos_id": 99}))
    monkeypatch.setattr(DocumentBatches, "SCAN_TOKENS", 3)
    limits = BatchConfig(
        limits={"max_sequence_length": 3, "token_capacity": 9, "max_sequences": 4}
    )
    training = Mock()
    training.get_config.return_value.batches = (limits,)

    def fit(batch):
        if len(batch) > 2:
            raise PackingError("two available sequence slots")
        return Mock()

    training.validate_batch.side_effect = fit
    batches = list(DocumentBatches(tmp_path, training=training))
    assert training.validate_batch.call_count > len(batches)
    examples = [datum for batch in batches for datum in batch]
    assert [d.inputs["tokens"].tolist() for d in examples] == [
        [1, 2],
        [3, 4, 5],
        [6, 7],
        [8],
        [9, 10],
    ]
    assert [d.loss_inputs["target_tokens"].tolist() for d in examples] == [
        [2, 99],
        [4, 5, 6],
        [7, 99],
        [99],
        [10, 99],
    ]
    for batch in batches:
        assert len(batch) <= 2
        assert sum(d.loss_inputs["weights"].sum() for d in batch) == pytest.approx(1)


def test_example_prepares_one_batch_ahead_and_traces_the_last_update(capsys):
    steps = 5
    trace = Mock()
    sent = []
    read = []
    completed = SimpleNamespace(loss=2.0, execution_seconds=0.25, traces=[trace])

    class StepFuture(Future):
        def result(self, timeout=0):
            # Fail immediately if the loop waits before preparing the next batch.
            return super().result(timeout)

    def batches():
        for index in range(steps):
            read.append(index)
            if sent:
                sent[-1].set_result(completed)
            yield text_batch([[1, 2, 3]])
        pytest.fail("read beyond the requested updates")

    def submit(batch, *, optim, runtime_trace):
        future = StepFuture()
        sent.append(future)
        if len(sent) == steps:
            future.set_result(completed)
        return future

    training = Mock()
    training.step.side_effect = submit
    train(training, batches(), steps=steps)
    calls = training.step.call_args_list
    assert len(read) == len(calls) == steps
    assert [c.kwargs["runtime_trace"] for c in calls] == [False] * (steps - 1) + [True]
    assert calls[0].kwargs["optim"]["lr"] == pytest.approx(5e-6)
    assert calls[-1].kwargs["optim"]["lr"] == pytest.approx(1e-6)
    trace.download_report.assert_called_once_with("traces/runtime.html")
    assert capsys.readouterr().out.count("done") == steps


def test_forced_stream_windows_match_prepacked_updates_without_document_boundaries(
    tmp_path,
):
    tokens = np.arange(18, dtype=np.uint32)
    tokens.tofile(tmp_path / "train.bin")
    (tokens % 3 != 0).astype(np.uint8).tofile(tmp_path / "train.mask.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 32}))
    training = Mock()
    training.get_config.return_value.batches = (
        BatchConfig(
            limits={"token_capacity": 8, "max_sequence_length": 4, "max_sequences": 4}
        ),
    )
    source = DocumentBatches(tmp_path, training=training, force_sequence_length=4)
    expected = TokenBatches(tmp_path, sequence_length=4, sequences_per_step=2)
    for batch, reference in zip(source, expected, strict=True):
        for actual, old in zip(batch, reference, strict=True):
            np.testing.assert_array_equal(actual.inputs["tokens"], old.inputs["tokens"])
            for key in old.loss_inputs:
                np.testing.assert_array_equal(
                    actual.loss_inputs[key], old.loss_inputs[key]
                )
    assert training.validate_batch.call_count == 2
    with pytest.raises(ValueError, match="document boundaries"):
        DocumentBatches(
            tmp_path,
            training=training,
            force_sequence_length=4,
            long_document_policy="drop",
        )
    with pytest.raises(ValueError, match="force_sequence_length"):
        DocumentBatches(tmp_path, training=training, force_sequence_length=5)


@pytest.mark.parametrize("policy", ["truncate", "drop"])
def test_long_document_policy_filters_before_forming_examples(tmp_path, policy):
    tokens = np.array(
        [1, 2, 99, 3, 4, 5, 6, 7, 99, 8, 9, 99, 10, 11, 12, 99], dtype=np.uint32
    )
    tokens.tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 100, "eos_id": 99}))
    training = Mock()
    training.get_config.return_value.batches = (
        BatchConfig(
            limits={"token_capacity": 12, "max_sequence_length": 3, "max_sequences": 8}
        ),
    )
    data = DocumentBatches(tmp_path, training=training, long_document_policy=policy)
    lengths = [len(d.inputs["tokens"]) for batch in data for d in batch]
    assert lengths == ([2, 3, 2, 3] if policy == "truncate" else [2, 2, 3])

    fixed = DocumentBatches(
        tmp_path,
        training=training,
        force_sequence_length=3,
        long_document_policy=policy,
    )
    windows = [d for batch in fixed for d in batch]
    kept = [*range(7 if policy == "truncate" else 3), *range(9, 16)]
    used = (len(kept) - 1) // 3 * 3
    assert all(len(d.inputs["tokens"]) == 3 for d in windows)
    np.testing.assert_array_equal(
        np.concatenate([d.inputs["tokens"] for d in windows]), tokens[kept[:used]]
    )
    np.testing.assert_array_equal(
        np.concatenate([d.loss_inputs["target_tokens"] for d in windows]),
        tokens[kept[1 : used + 1]],
    )
    np.testing.assert_array_equal(
        np.concatenate([d.loss_inputs["loss_mask"] for d in windows]),
        np.diff(kept)[:used] == 1,
    )
