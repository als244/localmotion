"""An opaque frozen lookup with GPU-visible rows and indices in pinned spill."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from localmotion.execution.file_cache import FileRowCache


# Compiled tasks see a tensor, never a Python file handle. Executor supplies
# its own bindings for the duration of the call, including recomputation.
active_caches: ContextVar[dict[int, FileRowCache] | None] = ContextVar(
    "active_caches", default=None
)


@torch.library.custom_op("localmotion::file_embedding", mutates_args=())
def file_embedding(
    tokens: torch.Tensor, table: torch.Tensor, scale: torch.Tensor | None
) -> torch.Tensor:
    """Read only the rows for this invocation, in cache-sized windows."""
    caches = active_caches.get()
    cache = None if caches is None else caches[table.data_ptr()].current()
    offset = 0 if cache is None else cache.offset_bytes
    if offset:
        table = table.as_strided(
            table.shape, table.stride(), offset // table.element_size()
        )
    rows, width = table.shape
    aligned = (table.nbytes + 7) // 8
    if table.untyped_storage().nbytes() < offset + (aligned + rows) * 8:
        raise ValueError("file embedding requires a mapped row cache and index scratch")
    slots = torch.empty(0, dtype=torch.long, device=table.device).set_(
        table.untyped_storage(), offset // 8 + aligned, (rows,), (1,)
    )
    count = tokens.numel()
    shape = (*tokens.shape, width)
    flat = tokens.contiguous().view(-1)
    out = (
        (scale if scale is not None else table).new_empty((count, width))
        if (scale is None or count > rows or not count)
        else None
    )
    for start in range(0, count, rows):
        length = min(count - start, rows)
        if cache is not None:
            cache.prepare(flat[start : start + length])
        if scale is None:
            assert out is not None
            torch.index_select(
                table, 0, slots[:length], out=out[start : start + length]
            )
        else:
            values = torch.ops.mlops.scaled_fp8_embedding.default(
                slots[:length], table, scale
            )
            if out is None:
                out = values
            else:
                out[start : start + length].copy_(values)
                del values
        if cache is not None:
            cache.record_read()
    assert out is not None
    return out.view(shape)


@file_embedding.register_fake
def _fake(
    tokens: torch.Tensor, table: torch.Tensor, scale: torch.Tensor | None
) -> torch.Tensor:
    return (scale if scale is not None else table).new_empty(
        (*tokens.shape, table.shape[1])
    )


FILE_EMBEDDING = torch.ops.localmotion.file_embedding.default
