"""Variable conversation boundaries and global assistant-token normalization."""

import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest

from examples.data.text import ConversationBatches
from examples.pipeline.glm53_flash import corpus as glm
from localmotion_client import BatchConfig
from localmotion_client.inputs.packing import PackingError


def corpus(path, rows):
    tokens, masks = [], []
    for sequence, mask in rows:
        tokens.extend([*sequence, 99])
        masks.extend([*mask, 0])
    np.asarray(tokens, dtype=np.uint32).tofile(path / "train.bin")
    np.asarray(masks, dtype=np.uint8).tofile(path / "train.mask.bin")
    (path / "meta.json").write_text(
        json.dumps(
            dict(
                dtype="uint32",
                vocab_size=100,
                rendered="chat_template",
                mask="assistant",
                eos_id=99,
            )
        )
    )
    return path


def read(path, **kwargs):
    return ConversationBatches(path, max_sequence_length=8, tokens_per_step=8, **kwargs)


def test_plan_aware_batches_carry_whole_conversations_and_renormalize(tmp_path):
    rows = [
        ([1, 2, 3, 4], [0, 0, 1, 1]),
        ([5, 6, 7, 8], [0, 1, 1, 1]),
        ([9, 10, 11], [0, 0, 1]),
        ([12, 13], [0, 1]),
    ]
    training = Mock()
    training.get_config.return_value.batches = (
        BatchConfig(
            limits={"token_capacity": 8, "max_sequence_length": 4, "max_sequences": 4}
        ),
    )

    def validate(batch):
        # The eight positions of [3, 3, 2] cannot fill two four-position buffers.
        if [len(record.inputs["tokens"]) for record in batch] == [3, 3, 2]:
            raise PackingError("whole conversations do not fit")
        return Mock()

    training.validate_batch.side_effect = validate
    batches = list(ConversationBatches(corpus(tmp_path, rows), training=training))
    assert [[record.inputs["tokens"][0] for record in batch] for batch in batches] == [
        [1, 5],
        [9, 12],
    ]
    for batch, supervised in zip(batches, (5, 2), strict=True):
        assert all(
            np.allclose(record.loss_inputs["weights"], 1 / supervised)
            for record in batch
        )
        assert (
            sum(record.loss_inputs["loss_mask"].sum() for record in batch) == supervised
        )


def test_default_sequence_allowance_matches_eightfold_packing_headroom(tmp_path):
    source = ConversationBatches(
        corpus(tmp_path, [([1, 2], [0, 1])] * 20),
        max_sequence_length=128,
        tokens_per_step=256,
    )
    assert source.max_sequences == 16
    assert [len(batch) for batch in source] == [16, 4]


def test_complete_variable_conversations_pack_by_tokens_and_shift_masks(tmp_path):
    source = read(
        corpus(
            tmp_path,
            [
                ([1, 2, 3, 4], [0, 0, 1, 1]),
                ([5, 6, 7, 8, 9, 10], [0, 0, 0, 1, 1, 1]),
                ([11, 12, 13], [0, 0, 1]),
            ],
        )
    )
    # Exercise a conversation crossing scanner chunks without whole-file indexing.
    source.SCAN_TOKENS = 4
    batches = list(source)
    assert [[len(d.inputs["tokens"]) for d in b] for b in batches] == [[3, 5], [2]]
    assert [d.inputs["tokens"].tolist() for d in batches[0]] == [
        [1, 2, 3],
        [5, 6, 7, 8, 9],
    ]
    assert [d.loss_inputs["target_tokens"].tolist() for d in batches[0]] == [
        [2, 3, 4],
        [6, 7, 8, 9, 10],
    ]
    assert [d.loss_inputs["loss_mask"].tolist() for d in batches[0]] == [
        [False, True, True],
        [False, False, True, True, True],
    ]
    assert all(np.allclose(d.loss_inputs["weights"], 1 / 5) for d in batches[0])
    for batch in batches:
        assert sum(
            float((d.loss_inputs["weights"] * d.loss_inputs["loss_mask"]).sum())
            for d in batch
        ) == pytest.approx(1)
    batches[0][0].inputs["tokens"][0] = 98
    assert next(iter(source))[0].inputs["tokens"][0] == 1


def test_count_limit_and_overlong_unsupervised_skips_keep_conversations_intact(
    tmp_path,
):
    source = read(
        corpus(
            tmp_path,
            [
                (list(range(12)), [1] * 12),  # Too long; never truncate.
                (
                    [2, 3],
                    [1, 0],
                ),  # Only original first token marked; no trained target.
                ([4], [1]),
                ([5, 6, 7], [0, 1, 1]),
                ([8, 9], [0, 1]),
            ],
        ),
        max_sequences=1,
    )
    batches = list(source)
    assert len(batches) == 2
    assert [b[0].inputs["tokens"].tolist() for b in batches] == [[5, 6], [8]]


def test_no_eligible_conversations_is_explicit(tmp_path):
    source = read(corpus(tmp_path, [([1, 2, 3], [0, 0, 0])]))
    with pytest.raises(ValueError, match="no supervised conversations"):
        list(source)


@pytest.mark.parametrize("damage", ["mask", "metadata", "boundary"])
def test_missing_chat_contract_is_rejected(tmp_path, damage):
    corpus(tmp_path, [([1, 2, 3], [0, 0, 1])])
    if damage == "mask":
        (tmp_path / "train.mask.bin").unlink()
    elif damage == "metadata":
        (tmp_path / "meta.json").write_text('{"vocab_size": 100}')
    else:
        np.asarray([1, 2, 3, 4], dtype=np.uint32).tofile(tmp_path / "train.bin")
    with pytest.raises(ValueError, match=r"missing loss mask|prepare_chat|incomplete"):
        read(tmp_path)


@pytest.mark.parametrize(
    "setting",
    [
        {"tokens_per_step": 0},
        {"max_sequence_length": 9},
        {"max_sequences": True},
    ],
)
def test_invalid_limits_fail_before_opening_corpus(tmp_path, setting):
    settings = dict(max_sequence_length=8, tokens_per_step=8, max_sequences=2)
    settings.update(setting)
    with pytest.raises(ValueError, match=r"positive integers|exceeds"):
        ConversationBatches(tmp_path, **settings)


def test_glm_client_checks_prepared_data_with_only_local_tokenizer_files(
    tmp_path, monkeypatch
):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_bytes(b"{}")
    (tokenizer / "chat_template.jinja").write_bytes(b"template")
    meta = {
        "sequence_length": 4,
        "tokenizer_sha256": hashlib.sha256(b"{}").hexdigest(),
        "chat_template_sha256": hashlib.sha256(b"template").hexdigest(),
        "records": [{"first_assistant_target": 3}],
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    np.arange(5, dtype="<u4").tofile(tmp_path / "train.bin")
    monkeypatch.setattr(glm, "TOKENIZER", tokenizer)
    monkeypatch.setattr(glm, "DATA", tmp_path)
    monkeypatch.setattr(glm, "SEQUENCE_LENGTH", 4)
    monkeypatch.setattr(glm, "STEPS", 1)
    monkeypatch.setattr(glm, "RANKS", 1)
    (record,) = next(glm.batches())
    assert record.loss_inputs["loss_mask"].tolist() == [False, False, True, True]
    assert np.allclose(record.loss_inputs["weights"], 0.5)
    (tokenizer / "chat_template.jinja").write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"chat_template\.jinja"):
        next(glm.batches())
