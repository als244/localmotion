"""Caller-owned next-token batches; only NumPy and the lightweight client."""

import hashlib
import json
from pathlib import Path

import numpy as np

from localmotion_client.inputs.packing import PackingError
from localmotion_client.text import text_batch, text_datum


class _TokenCorpus:
    SCAN_TOKENS = 64 << 10

    def __init__(self, directory, split):
        if split not in {"train", "val"}:
            raise ValueError("train/val split required")
        root = Path(directory).resolve()
        with (root / "meta.json").open("rb") as stream:
            raw = stream.read((64 << 10) + 1)
        if len(raw) > 64 << 10:
            raise ValueError("corpus metadata exceeds 64 KiB")
        metadata = json.loads(raw)
        self.metadata = metadata
        if metadata.get("dtype", "uint32") != "uint32":
            raise ValueError("expected a uint32 token corpus")
        self.vocab_size = metadata["vocab_size"]
        if type(self.vocab_size) is not int or self.vocab_size < 1:
            raise ValueError("corpus vocabulary size must be a positive integer")
        path = root / f"{split}.bin"
        facts = path.stat()
        self.tokens = np.memmap(path, dtype=np.uint32, mode="r")
        self.identity = {
            "path": str(path),
            "size_bytes": facts.st_size,
            "mtime_ns": facts.st_mtime_ns,
            "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        }
        mask_path = root / f"{split}.mask.bin"
        self.masks = None
        if mask_path.exists():
            mask_facts = mask_path.stat()
            if mask_facts.st_size != len(self.tokens):
                raise ValueError("corpus loss mask must contain one byte per token")
            self.masks = np.memmap(mask_path, dtype=np.uint8, mode="r")
            self.identity["mask"] = {
                "path": str(mask_path),
                "size_bytes": mask_facts.st_size,
                "mtime_ns": mask_facts.st_mtime_ns,
            }
        elif metadata.get("mask") is not None:
            raise ValueError("corpus metadata declares a missing loss mask")

    def document_spans(self, separator):
        """Yield token ranges in file order, including each document's end token."""
        start = 0
        for offset in range(0, len(self.tokens), self.SCAN_TOKENS):
            block = self.tokens[offset : offset + self.SCAN_TOKENS]
            for relative in np.flatnonzero(block == separator):
                stop = offset + int(relative) + 1
                yield start, stop
                start = stop


def _fit_batch(pieces, training):
    # The aggregate limit can fit even when whole sequences cannot occupy
    # the remaining slots in individual buffers. Carry a suffix to the next
    # update and normalize only the targets in the accepted prefix.
    count = len(pieces)
    drop = 1
    while True:
        sequences, masks = zip(*pieces[:count], strict=True)
        batch = text_batch(sequences, loss_masks=masks)
        try:
            if training is not None:
                training.validate_batch(batch).result()
            return count, batch
        except PackingError:
            if count == 1:
                raise
        count = max(1, count - drop)
        drop *= 2


def _batches(pieces, capacity, max_sequences, training):
    following = next(pieces, None)
    buffered = []
    positions = 0
    while following is not None or buffered:
        while following is not None and len(buffered) < max_sequences:
            length = len(following[0]) - 1
            if positions + length > capacity:
                break
            buffered.append(following)
            positions += length
            following = next(pieces, None)
        count, batch = _fit_batch(buffered, training)
        positions -= sum(len(tokens) - 1 for tokens, _ in buffered[:count])
        del buffered[:count]
        yield batch


class DocumentBatches(_TokenCorpus):
    """Form plan-sized batches from whole documents or fixed next-token windows."""

    def __init__(
        self,
        directory,
        *,
        training,
        split="train",
        force_sequence_length=None,
        long_document_policy="splice",
    ):
        super().__init__(directory, split)
        self.training = training
        limits = training.get_config().batches[0].limits
        self.capacity = limits["token_capacity"]
        self.max_length = min(limits["max_sequence_length"], self.capacity)
        self.max_sequences = limits["max_sequences"]
        if long_document_policy not in ("splice", "truncate", "drop"):
            raise ValueError("long_document_policy must be splice, truncate or drop")
        if force_sequence_length is not None and (
            type(force_sequence_length) is not int
            or not 1 <= force_sequence_length <= self.max_length
        ):
            raise ValueError(
                "force_sequence_length must be positive and fit the batch limits"
            )
        self.force_sequence_length = force_sequence_length
        self.long_document_policy = long_document_policy
        self.separator = self.metadata.get("eos_id")
        if force_sequence_length is None or long_document_policy != "splice":
            if (
                type(self.separator) is not int
                or not 0 <= self.separator < self.vocab_size
            ):
                raise ValueError(
                    "document boundaries require an end-of-document token ID"
                )
            if self.tokens[-1] != self.separator:
                raise ValueError("pretraining corpus has an incomplete final document")

    def _documents(self):
        for start, stop in self.document_spans(self.separator):
            if stop - start - 1 > self.max_length:
                if self.long_document_policy == "drop":
                    continue
                if self.long_document_policy == "truncate":
                    stop = start + self.max_length + 1
            yield start, stop

    def _slice(self, start, stop):
        mask = None if self.masks is None else self.masks[start:stop]
        return self.tokens[start:stop], mask

    def _fixed_windows(self, length):
        if self.long_document_policy == "splice":
            for start in range(0, len(self.tokens) - length, length):
                yield self._slice(start, start + length + 1)
            return

        # Join retained spans one window at a time. Mask a prediction across a
        # discarded span because those two tokens were never neighbors.
        size = length + 1
        tokens = np.empty(size, dtype=self.tokens.dtype)
        mask = np.empty(size, dtype=bool)
        used, previous_stop = 0, 0
        for start, stop in self._documents():
            while start < stop:
                take = min(size - used, stop - start)
                part, part_mask = self._slice(start, start + take)
                tokens[used : used + take] = part
                mask[used : used + take] = True if part_mask is None else part_mask
                if start != previous_stop:
                    mask[used] = False
                used += take
                start += take
                previous_stop = start
                if used == size:
                    yield tokens, mask
                    last = tokens[-1]
                    tokens = np.empty_like(tokens)
                    mask = np.empty_like(mask)
                    tokens[0], mask[0], used = last, False, 1

    def _pieces(self):
        if self.force_sequence_length is not None:
            yield from self._fixed_windows(self.force_sequence_length)
            return
        for start, stop in self._documents():
            # Adjacent pieces share one boundary token for next-token prediction.
            for first in range(start, stop - 1, self.max_length):
                yield self._slice(first, min(first + self.max_length + 1, stop))

    def __iter__(self):
        pieces = (
            (tokens, mask)
            for tokens, mask in self._pieces()
            if mask is None or np.any(mask[1:])
        )
        yield from _batches(pieces, self.capacity, self.max_sequences, self.training)


class TokenBatches(_TokenCorpus):
    """Fixed contiguous windows for next-token pretraining."""

    def __init__(
        self,
        directory,
        sequence_length,
        sequences_per_step,
        *,
        split="train",
        normalize=True,
    ):
        if min(sequence_length, sequences_per_step) < 1:
            raise ValueError("positive sequence/batch sizes required")
        super().__init__(directory, split)
        self.length, self.count = sequence_length, sequences_per_step
        self.positions = sequence_length * sequences_per_step
        if type(normalize) is not bool:
            raise TypeError("normalize must be boolean")
        self.normalize = normalize
        self.identity.update(sequence_length=self.length, sequences_per_step=self.count)
        if not len(self):
            raise ValueError("corpus is shorter than one complete update")

    def __len__(self):
        return (len(self.tokens) - 1) // self.positions

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("update lies outside the corpus")
        start = index * self.positions
        offsets = range(start, start + self.positions, self.length)
        sequences = [
            self.tokens[offset : offset + self.length + 1] for offset in offsets
        ]
        masks = [
            None
            if self.masks is None
            else self.masks[offset : offset + self.length + 1]
            for offset in offsets
        ]
        if self.normalize:
            return text_batch(sequences, loss_masks=masks)
        # Each Datum attends independently. Composed objectives can use unit
        # weights and apply their common normalization at the optimizer instead.
        return [
            text_datum(
                tokens,
                loss_mask=mask,
                weights=1.0,
            )
            for tokens, mask in zip(sequences, masks, strict=True)
        ]


class ConversationBatches(_TokenCorpus):
    """Complete variable-length conversations, grouped by a global token budget.

    Conversation separators come from prepare_chat's metadata and cannot occur
    inside a rendered conversation. Overlong and unsupervised conversations are
    skipped; no conversation is truncated or joined to another. This helper
    uses the first global batch configuration of a supplied training client
    and carries whole conversations forward when its prepared microbatches fill.
    Offline callers can supply explicit token and sequence limits.
    """

    def __init__(
        self,
        directory,
        *,
        training=None,
        max_sequence_length=None,
        tokens_per_step=None,
        max_sequences=None,
        split="train",
    ):
        self.training = training
        limits = training.get_config().batches[0].limits if training is not None else {}
        if tokens_per_step is None:
            tokens_per_step = limits.get("token_capacity")
        if type(tokens_per_step) is not int or tokens_per_step < 1:
            raise ValueError("conversation and batch limits must be positive integers")
        if max_sequence_length is None and training is not None:
            max_sequence_length = min(tokens_per_step, limits["max_sequence_length"])
        if type(max_sequence_length) is not int or max_sequence_length < 1:
            raise ValueError("conversation and batch limits must be positive integers")
        if max_sequences is None:
            max_sequences = limits.get(
                "max_sequences",
                8
                * ((tokens_per_step + max_sequence_length - 1) // max_sequence_length),
            )
        if type(max_sequences) is not int or max_sequences < 1:
            raise ValueError("conversation and batch limits must be positive integers")
        if max_sequence_length > tokens_per_step:
            raise ValueError(
                "maximum conversation length exceeds the step token budget"
            )
        if training is not None and (
            tokens_per_step > limits["token_capacity"]
            or max_sequence_length > limits["max_sequence_length"]
            or max_sequences > limits["max_sequences"]
        ):
            raise ValueError("conversation limits exceed the prepared global batch")
        super().__init__(directory, split)
        self.separator = self.metadata.get("eos_id")
        if (
            self.metadata.get("rendered") != "chat_template"
            or self.masks is None
            or type(self.separator) is not int
            or not 0 <= self.separator < self.vocab_size
        ):
            raise ValueError(
                "expected a prepare_chat corpus with masks and conversation separators"
            )
        if self.tokens[-1] != self.separator:
            raise ValueError("chat corpus has an incomplete final conversation")
        self.max_length, self.capacity, self.max_sequences = (
            max_sequence_length,
            tokens_per_step,
            max_sequences,
        )
        self.identity.update(
            max_sequence_length=max_sequence_length,
            tokens_per_step=tokens_per_step,
            max_sequences=max_sequences,
        )

    def _conversations(self):
        found = False
        for first, stop in self.document_spans(self.separator):
            end = stop - 1  # The separator sits outside the rendered conversation.
            length = end - first - 1  # Shift original tokens for next-token targets.
            if not 0 < length <= self.max_length:
                continue
            mask = self.masks[first:end]
            if np.any(mask[1:]):
                found = True
                yield self.tokens[first:end], mask
        if not found:
            raise ValueError(
                "chat corpus contains no supervised conversations "
                "within the length limit"
            )

    def __iter__(self):
        yield from _batches(
            self._conversations(), self.capacity, self.max_sequences, self.training
        )


def validate_vocabulary(preview, *sources):
    """Check token corpora before preparation or worker acquisition."""
    vocabulary = preview.config.model.config["architecture"]["vocab_size"]
    if any(source is not None and source.vocab_size > vocabulary for source in sources):
        raise ValueError("corpus vocabulary exceeds model vocabulary")
