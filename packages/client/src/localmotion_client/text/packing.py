"""Form updates in sequence order and validate them against admitted layouts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._records import integer
from ..datum import Datum
from ..inputs.packing import PackingError
from .batch import _normalize, text_datum

if TYPE_CHECKING:
    from ..training import TrainingClient


def _fit(records: list[Datum], training: TrainingClient | None) -> list[Datum]:
    if training is None:
        return _normalize(records)
    # Try the full update first. A greedy physical packer need not be monotone,
    # so keep the best prefix actually validated, including its loss weights.
    # Shorter prefixes before the first supervised record have no mean.
    first = next(
        (
            i
            for i, item in enumerate(records)
            if "loss_mask" not in item.loss_inputs
            or np.any(item.loss_inputs["loss_mask"])
        ),
        len(records) - 1,
    )
    lo, hi = first, len(records) + 1
    count = len(records)
    best = []
    while lo + 1 < hi:
        batch = _normalize(records[:count])
        try:
            training.validate_batch(batch).result()
        except PackingError:
            if count == first + 1:
                raise
            hi = count
        else:
            lo, best = count, batch
        count = (lo + hi) // 2
    return best


def pack_text_batches(
    sequences: Iterable[Any],
    *,
    loss_masks: Iterable[Any] | None = None,
    training: TrainingClient | None = None,
    token_capacity: int | None = None,
    max_sequences: int | None = None,
    max_sequence_length: int | None = None,
    long_sequence: Literal["error", "truncate", "drop"] = "error",
    drop_last: bool = False,
) -> Iterator[list[Datum]]:
    """Stream next-token batches in input order with a mean over trained targets.

    A sequence of N + 1 raw tokens occupies N positions. With a training client
    each yielded batch has passed its packing check. Records that do not fit
    carry over to the next batch. Without a client only logical limits apply.

    Parameters
    ----------
    sequences : iterable of array_like of int
        CPU token sequences as in `text_datum`.
    loss_masks : iterable of array_like of bool, optional
        One mask per sequence, aligned with the original tokens.
    training : TrainingClient, optional
        Supplies limits and checks physical layouts. Explicit limits can
        tighten the prepared limits.
    token_capacity : int, optional
        Maximum positions per batch. Required without a client.
    max_sequences : int, optional
        Maximum records per batch. Defaults to the client's limit or the
        token capacity.
    max_sequence_length : int, optional
        Maximum positions per record. Defaults to the client's limit or the
        token capacity. Each record must also fit the batch.
    long_sequence : {"error", "truncate", "drop"}, default "error"
        Reject an overlong sequence, keep its prefix or skip it.
    drop_last : bool, default False
        Omit the last batch if it fills neither logical limit.

    Yields
    ------
    list of Datum
        One independently normalized update as in `text_batch`.

    Raises
    ------
    ValueError
        For invalid limits, sequences or masks, a batch without trained
        targets, or an overlong record under the default policy.
    PackingError
        If even one record cannot fit any admitted layout.
    """
    limits = training.get_config().batches[0].limits if training is not None else {}

    def limit(key: str, value: int | None, default: int | None = None) -> int:
        ceiling = integer(limits[key], key, minimum=1) if key in limits else None
        if value is None:
            value = ceiling if ceiling is not None else default
        if value is None:
            raise ValueError(f"{key} is required without training")
        result = integer(value, key, minimum=1)
        if ceiling is not None and result > ceiling:
            raise ValueError(f"{key} exceeds the prepared limit")
        return result

    capacity = limit("token_capacity", token_capacity)
    slots = limit("max_sequences", max_sequences, capacity)
    length = min(capacity, limit("max_sequence_length", max_sequence_length, capacity))
    if long_sequence not in ("error", "truncate", "drop"):
        raise ValueError("long_sequence must be error, truncate or drop")

    pieces = (
        ((tokens, None) for tokens in sequences)
        if loss_masks is None
        else zip(sequences, loss_masks, strict=True)
    )
    records: list[Datum] = []
    positions = 0

    def take() -> list[Datum]:
        nonlocal positions
        batch = _fit(records, training)
        positions -= sum(len(item.inputs["tokens"]) for item in batch)
        del records[: len(batch)]
        return batch

    for tokens, mask in pieces:
        datum = text_datum(tokens, loss_mask=mask)
        size = len(datum.inputs["tokens"])
        if size > length:
            if long_sequence == "error":
                raise ValueError(f"sequence has {size} positions, limit is {length}")
            if long_sequence == "drop":
                continue
            datum = Datum(
                inputs={"tokens": datum.inputs["tokens"][:length]},
                loss_inputs={k: v[:length] for k, v in datum.loss_inputs.items()},
            )
            size = length
        while positions + size > capacity:
            yield take()
        records.append(datum)
        positions += size
        if positions == capacity or len(records) == slots:
            yield take()
    while records:
        batch = take()
        if records or not drop_last:
            yield batch
