"""Decoder head features and differentiable target-logprob reference helpers.

Shared scalar objectives consume the exposed head through its bounded objective
operation. Direct per-token callers and ordinary reference models use the
projection helper, whose retained training memory is not bounded by its chunks.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from localmotion_workloads.models.decoder.packing import ContextLengths, SequenceLengths

TARGET_LOGIT_BYTES = 64 << 20


def decoder_token_features(self, tokens, sequence_lengths=None, **inputs):
    """Expose the model-defined head so objectives can reduce inside its chunks."""
    if "context_boundaries" in inputs:
        sequence_lengths = ContextLengths(
            sequence_lengths,
            inputs.pop("context_boundaries"),
            inputs.pop("context_history", None),
        )
    return {
        "head_hidden": self.hidden(tokens, sequence_lengths, **inputs),
        "head": self.lm_head,
    }


def decoder_target_logprobs(
    self,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    sequence_lengths: SequenceLengths = None,
    *,
    head_chunk_size: int | None = None,
) -> torch.Tensor:
    """Shared model method for decoders exposing ``hidden`` and ``lm_head``."""
    return target_logprobs(
        self.hidden(tokens, sequence_lengths),
        self.lm_head,
        targets,
        chunk_size=head_chunk_size,
    )


def target_logprobs(
    hidden: torch.Tensor,
    head: nn.Linear,
    targets: torch.Tensor,
    *,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Return FP32 target logprobs with the original target shape.

    The default limits each FP32 logits block to 64 MiB or one vocabulary row,
    whichever is larger. An explicit positive row count replaces that default.
    This bounds each projection, not total retained training memory. Calling the
    ordinary head preserves installed LoRA transformations and parameter ties.
    """
    if hidden.ndim < 1 or hidden.shape[-1] != head.in_features:
        raise ValueError("hidden width differs from the language model head")
    rows = hidden.numel() // hidden.shape[-1]
    if targets.numel() != rows:
        raise ValueError("target logprobs require one target per hidden row")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("head chunk_size must be a positive integer")
    chunk = (
        max(1, TARGET_LOGIT_BYTES // (4 * head.out_features))
        if chunk_size is None
        else chunk_size
    )
    flat = hidden.reshape(rows, hidden.shape[-1])
    labels = targets.reshape(-1).long()
    if rows == 0:
        return -F.cross_entropy(
            head(flat).float(), labels, reduction="none"
        ).reshape_as(targets)
    values = [
        -F.cross_entropy(
            head(flat[start : start + chunk]).float(),
            labels[start : start + chunk],
            reduction="none",
        )
        for start in range(0, rows, chunk)
    ]
    return torch.cat(values).reshape_as(targets)


def auxiliary_share(
    auxiliary: torch.Tensor, targets: torch.Tensor, reduction: str
) -> torch.Tensor:
    """A per-microbatch auxiliary term -- a router's balance loss -- on the
    same footing as the cross entropy: as it is under ``"mean"``, and weighted
    by the positions the targets train under ``"sum"``, so a step's sum over
    microbatches divided by its trained positions gives the mean plus the
    token-weighted auxiliary, whatever the microbatch geometry."""

    if reduction == "sum":
        return auxiliary * targets.ne(-100).sum()
    return auxiliary


def language_model_loss(
    hidden: torch.Tensor,
    head: nn.Linear,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """The next-token cross entropy: its mean over the positions the targets
    train, or its sum for a caller dividing by a total of its own. A target of
    ``-100`` trains nothing and counts in neither."""

    logits = head(hidden)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1).long(),
        reduction=reduction,
    )


def token_features(
    model,
    tokens,
    sequence_lengths=None,
    *,
    router_mask=None,
    router_statistics=False,
    **inputs,
):
    """Model-defined head inputs and optional router statistics in one pass."""
    if "context_boundaries" in inputs:
        sequence_lengths = ContextLengths(
            sequence_lengths,
            inputs.pop("context_boundaries"),
            inputs.pop("context_history", None),
        )
    if not router_statistics:
        hidden, _ = model.hidden(tokens, sequence_lengths, **inputs)
        return {"head_hidden": hidden, "head": model.lm_head}
    hidden, _, statistics = model.hidden(
        tokens,
        sequence_lengths,
        return_metrics=True,
        router_mask=router_mask,
        detach_metrics=False,
        **inputs,
    )
    return {
        "head_hidden": hidden,
        "head": model.lm_head,
        "router_counts": statistics["expert_counts"],
        "router_probability_sum": statistics["probability_sum"],
        "router_rows": tokens.new_tensor(tokens.numel())
        if router_mask is None
        else router_mask.sum(),
        "router_top_k": model.config.top_k,
        **(
            {"context_size": sequence_lengths.boundaries.shape[0] - 1}
            if isinstance(sequence_lengths, ContextLengths)
            else {}
        ),
    }


def token_outputs(
    model,
    tokens,
    targets=None,
    sequence_lengths=None,
    *,
    router_mask=None,
    head_chunk_size=None,
):
    """Sufficient router statistics plus optional target logprobs in one pass."""
    features = token_features(
        model,
        tokens,
        sequence_lengths,
        router_mask=router_mask,
        router_statistics=True,
    )
    result = {
        name: value for name, value in features.items() if name.startswith("router_")
    }
    if targets is not None:
        result["logprobs"] = target_logprobs(
            features["head_hidden"],
            features["head"],
            targets,
            chunk_size=head_chunk_size,
        )
    return result
