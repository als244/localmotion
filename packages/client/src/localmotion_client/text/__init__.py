"""CPU text conveniences; arbitrary Datum fields are never shifted implicitly."""

from .batch import text_batch, text_datum
from .packing import pack_text_batches
from .preparation import text_build_candidates
from .statistics import text_batch_statistics

__all__ = [
    "pack_text_batches",
    "text_batch",
    "text_batch_statistics",
    "text_build_candidates",
    "text_datum",
]
