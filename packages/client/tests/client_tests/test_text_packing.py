from unittest.mock import Mock

import numpy as np
import pytest

from localmotion_client import BatchConfig
from localmotion_client.inputs.packing import PackingError
from localmotion_client.text import pack_text_batches


def _training(slots):
    training = Mock()
    training.get_config.return_value.batches = (
        BatchConfig(
            limits={
                "token_capacity": 65536,
                "max_sequence_length": 4096,
                "max_sequences": 512,
            }
        ),
    )

    def check(batch):
        if len(batch) > slots:
            raise PackingError("no slots")
        return Mock()

    training.validate_batch.side_effect = check
    return training


def test_validate_refines_failed_prefix_and_carries_every_record():
    training = _training(128)
    batches = list(
        pack_text_batches((np.full(257, i) for i in range(256)), training=training)
    )
    assert [len(b) for b in batches] == [128, 128]
    assert [d.inputs["tokens"][0] for b in batches for d in b] == list(range(256))
    assert training.validate_batch.call_count <= 11
    for b in batches:
        for item in b:
            np.testing.assert_array_equal(item.loss_inputs["weights"], 1 / (128 * 256))


def test_masks_and_short_last_batch():
    records = [[1, 2, 3], [4, 5], [6, 7], [8, 9]]
    masks = [[1, 0, 0], [0, 1], [0, 1], [0, 1]]
    a, b = pack_text_batches(records, loss_masks=iter(masks), training=_training(3))
    np.testing.assert_array_equal(a[0].loss_inputs["loss_mask"], [False, False])
    np.testing.assert_array_equal(a[2].loss_inputs["weights"], [0.5])
    np.testing.assert_array_equal(b[0].loss_inputs["weights"], [1.0])


def test_streaming_and_drop_last():
    seqs = iter([[1, 2], [3, 4], [5, 6]])
    assert [
        len(b) for b in pack_text_batches(seqs, token_capacity=2, drop_last=True)
    ] == [2]
    assert not list(pack_text_batches([], token_capacity=1))
    assert [
        len(b)
        for b in pack_text_batches(
            [[1, 2]] * 5, token_capacity=10, max_sequences=2, drop_last=True
        )
    ] == [2, 2]
    assert [len(b) for b in pack_text_batches([[0, 1, 2]] * 3, token_capacity=3)] == [
        1,
        1,
        1,
    ]


def test_long_sequence_and_truncated_masks():
    seqs = [[1, 2, 3, 4]]
    with pytest.raises(ValueError, match="3 positions"):
        list(pack_text_batches(seqs, token_capacity=2))
    assert not list(pack_text_batches(seqs, token_capacity=2, long_sequence="drop"))
    (batch,) = pack_text_batches(
        seqs,
        loss_masks=[[0, 0, 1, 1]],
        token_capacity=10,
        max_sequence_length=2,
        long_sequence="truncate",
    )
    loss = batch[0].loss_inputs
    np.testing.assert_array_equal(loss["target_tokens"], [2, 3])
    np.testing.assert_array_equal(loss["loss_mask"], [False, True])
    np.testing.assert_array_equal(loss["weights"], [1, 1])


def test_failures_do_not_silently_drop_records():
    with pytest.raises(PackingError):
        list(pack_text_batches([[1, 2]], training=_training(0)))
    training = _training(1)
    training.validate_batch.side_effect = RuntimeError("service unavailable")
    with pytest.raises(RuntimeError, match="service unavailable"):
        list(pack_text_batches([[1, 2]] * 3, training=training))
    assert training.validate_batch.call_count == 1
    for options in (
        {},
        {"training": _training(1), "max_sequences": 513},
        {"token_capacity": True},
        {"token_capacity": 3, "loss_masks": []},
        {"token_capacity": 3, "loss_masks": [[0, 0]]},
        {"token_capacity": 3, "long_sequence": "splice"},
    ):
        with pytest.raises(ValueError):
            list(pack_text_batches([[1, 2]], **options))
