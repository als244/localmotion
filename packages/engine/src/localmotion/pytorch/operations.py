"""Matrix products with explicit output and gradient destinations."""

from __future__ import annotations

import torch

#: The ATen overloads that add a product into a tensor in place, at that
#: tensor's dtype, by the tensor's rank: a matrix, or a batch of matrices.
ADDING_INTO = {
    2: torch.ops.aten.addmm.dtype_out,
    3: torch.ops.aten.baddbmm.dtype_out,
}


@torch.library.custom_op(
    "localmotion::accumulate_matmul_", mutates_args=("accumulator",)
)
def accumulate_matmul_(
    accumulator: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    """Add ``left @ right`` into ``accumulator`` in place, at its dtype.

    The multiply adds the accumulator as it writes its result -- cuBLAS's
    ``C = A @ B + C`` -- so the product is never written anywhere first and
    read back. ATen's ``addmm`` and ``baddbmm`` do this when their ``out`` is
    their ``self``; this operation exists because the graphs LocalMotion
    compiles are traced again through decompositions that do not take
    ``out``.
    """

    ADDING_INTO[accumulator.dim()](
        accumulator, left, right, accumulator.dtype, out=accumulator
    )


@accumulate_matmul_.register_fake
def _accumulate_matmul_fake(
    accumulator: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    del accumulator, left, right


@torch.library.custom_op("localmotion::matmul_into", mutates_args=("out",))
def matmul_into(out: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Overwrite a disjoint slice with a dense, same-dtype mm or bmm.

    An ordinary ATen out argument can be functionalized back into a fresh
    matrix product and a copy. This schema keeps the write visible during
    compilation and calls the original Torch out variant at execution.
    """
    if (
        left.ndim not in (2, 3)
        or right.ndim != left.ndim
        or left.shape[:-2] != right.shape[:-2]
        or left.shape[-1] != right.shape[-2]
        or out.shape != (*left.shape[:-1], right.shape[-1])
        or out.dtype != left.dtype
        or out.dtype != right.dtype
        or not out.is_contiguous()
        or torch._C._overlaps(out, left)
        or torch._C._overlaps(out, right)
    ):
        raise ValueError("expected a disjoint contiguous matrix product destination")
    if left.ndim == 2:
        torch.mm(left, right, out=out)
    else:
        torch.bmm(left, right, out=out)


@matmul_into.register_fake
def _matmul_into_fake(
    out: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    del out, left, right


#: The operation as a graph calls it.
ACCUMULATE_MATMUL = torch.ops.localmotion.accumulate_matmul_.default
MATMUL_INTO = torch.ops.localmotion.matmul_into.default

__all__ = [
    "ACCUMULATE_MATMUL",
    "ADDING_INTO",
    "MATMUL_INTO",
    "accumulate_matmul_",
    "matmul_into",
]
