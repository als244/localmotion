"""Which of a stage's outputs a backward can be taken through.

The captured objective seeds differentiation at its loss. Stage capture
uses these positions to check each cotangent as it follows the backward graph.
"""

from __future__ import annotations

import torch
from torch.utils._pytree import tree_flatten


def differentiable_output_positions(output: object) -> tuple[int, ...]:
    """Return the flattened output positions a gradient can flow back through.

    A value qualifies when it carries a gradient and is continuous. Integer
    and boolean values are control: they select kernels and index memory, and
    nothing differentiates them.
    """

    leaves, _ = tree_flatten(output)
    return tuple(
        position
        for position, value in enumerate(leaves)
        if isinstance(value, torch.Tensor)
        and value.requires_grad
        and (value.is_floating_point() or value.is_complex())
    )


__all__ = ["differentiable_output_positions"]
