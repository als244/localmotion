"""Read complete next-token windows, cycling through the corpus in order."""

import json
import os
from itertools import count
from pathlib import Path

import numpy as np

from localmotion_client.text import text_batch


def batches(batch_config):
    limits = batch_config.limits
    sequence_length = limits["max_sequence_length"]
    sequences, remainder = divmod(limits["token_capacity"], sequence_length)
    if remainder or not 1 <= sequences <= limits["max_sequences"]:
        raise ValueError("The planned update must fit whole fixed-length sequences")

    directory = Path(os.environ["QWEN_DATA"])
    metadata = json.loads((directory / "meta.json").read_text())
    if metadata["tokenizer"] != "Qwen/Qwen3-30B-A3B" or metadata["dtype"] != "uint32":
        raise ValueError("Expected a Qwen3-30B-A3B uint32 token corpus")
    tokens = np.memmap(directory / "train.bin", dtype=np.uint32, mode="r")
    windows = (len(tokens) - 1) // sequence_length
    if not windows:
        raise ValueError("Corpus is shorter than a full sequence")
    for first in count(0, sequences):
        starts = (
            (i % windows) * sequence_length for i in range(first, first + sequences)
        )
        yield text_batch(
            tokens[start : start + sequence_length + 1] for start in starts
        )
