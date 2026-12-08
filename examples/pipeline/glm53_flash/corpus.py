"""Yield eight full-length examples with loss on the assistant answer and its EOS."""

import hashlib
import json

import numpy as np

from localmotion_client.text import text_batch

from .settings import CHECKPOINT, DATA, RANKS, SEQUENCE_LENGTH, STEPS


def batches():
    meta = json.loads((DATA / "meta.json").read_text())
    width = SEQUENCE_LENGTH + 1
    rows = meta["records"]
    if meta["sequence_length"] != SEQUENCE_LENGTH or len(rows) < RANKS * STEPS:
        raise ValueError(f"Expected at least {RANKS * STEPS} full-length GLM sequences")
    for key, filename in (
        ("tokenizer_sha256", "tokenizer.json"),
        ("chat_template_sha256", "chat_template.jinja"),
    ):
        if (
            hashlib.sha256((CHECKPOINT / filename).read_bytes()).hexdigest()
            != meta[key]
        ):
            raise ValueError(f"Prepared corpus differs from checkpoint {filename}")
    tokens = np.memmap(DATA / "train.bin", dtype="<u4", mode="r").reshape(
        len(rows), width
    )
    positions = np.arange(width)
    for offset in range(0, RANKS * STEPS, RANKS):
        starts = [
            row["first_assistant_target"] for row in rows[offset : offset + RANKS]
        ]
        if not all(0 < first < width - 1 for first in starts):
            raise ValueError("A conversation has no supervised answer")
        yield text_batch(
            tokens[offset : offset + RANKS],
            loss_masks=[positions >= first for first in starts],
        )
