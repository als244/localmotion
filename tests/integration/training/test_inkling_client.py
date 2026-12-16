"""Inkling context lengths share a token stream and an optimizer batch."""

import json
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from examples.client import inkling2_mini_8gib, inkling2_mini_64k, inkling2_mini_lora
from localmotion_client import BatchConfig, Memory
from localmotion_client.text import text_build_candidates


@pytest.mark.parametrize(
    "demo,device_gib,length,count,microbatches,retention",
    [
        (inkling2_mini_8gib, 8, 8192, 8, [8192, 16384, 32768], ["cost-input"]),
        (inkling2_mini_lora, 30, 8192, 8, [8192, 16384, 32768], ["cost-input"]),
        (inkling2_mini_64k, 30, 65536, 1, [65536], ["cost-input", "cost-attention"]),
    ],
)
def test_inkling_contexts(
    monkeypatch, tmp_path, demo, device_gib, length, count, microbatches, retention
):
    tokens = np.arange(65537, dtype=np.uint32)
    tokens.tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 200058}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["demo", "--data", ".", "--steps", "1"])

    class BatchReceived(Exception):
        pass

    service = MagicMock()
    monkeypatch.setattr(inkling2_mini_lora, "ServiceClient", service)
    create = service.return_value.create_training_client
    create.return_value.session_id = "test"
    create.return_value.run_id = "test"
    training = create.return_value.result.return_value
    training.get_config.return_value.to_dict.return_value = {}
    training.validate_batch.side_effect = BatchReceived
    with pytest.raises(BatchReceived):
        demo.main()

    request = create.call_args.kwargs
    assert request["memory"] == Memory(device_gib, 64)
    assert request["global_batch"] == BatchConfig(
        limits={
            "token_capacity": 65536,
            "max_sequence_length": length,
            "max_sequences": count,
        }
    )
    assert request["build_candidates"] == text_build_candidates(
        microbatch_tokens=microbatches, retention=retention
    )
    (batch,) = training.validate_batch.call_args.args
    assert [len(d.inputs["tokens"]) for d in batch] == [length] * count
    targets = np.concatenate([d.loss_inputs["target_tokens"] for d in batch])
    np.testing.assert_array_equal(targets, tokens[1:])
