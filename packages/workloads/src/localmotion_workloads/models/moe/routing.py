"""Expert dispatch and masked router statistics for routed decoders."""

import torch
from mlops.providers.routed_rows import routing, routing_logits


def masked_statistics(hidden, weight, mask, *, top_k, routing_mode):
    """Use the provider's router precision/selection with fixed-size buffers.

    The fused expert operation currently exposes only all-row summaries. This
    extra router projection supplies masked statistics without repeating the
    transformer or changing expert output. Shapes depend on T, E and K, never
    on the number of valid rows or the distribution of expert assignments.
    """
    flat = hidden.reshape(-1, hidden.shape[-1])
    logits = routing_logits(flat, weight)
    _, ids = routing(logits, top_k, routing_mode)
    return masked_summaries(logits, ids, mask)


def masked_summaries(logits, ids, mask):
    """Reduce already selected routes without another projection or top-k call."""
    active = mask.reshape(-1)
    assignments = active[:, None].expand_as(ids).reshape(-1).long()
    counts = torch.zeros(logits.shape[1], dtype=torch.int64, device=logits.device)
    counts = counts.scatter_add(0, ids.reshape(-1).long(), assignments)
    probabilities = torch.where(active[:, None], logits.softmax(-1), 0.0).sum(0)
    return counts, probabilities


def parallel_forward(experts, hidden, router_weight, *, router_mask=None):
    from mlops.expert_parallel.quack.router import route_op
    from mlops.kernels.router import routed_logits

    c = experts.config
    flat = hidden.reshape(-1, c.model_dim)
    logits = routed_logits(
        flat,
        router_weight,
        weight_grad_dtype=c.router_weight_grad_dtype,
    )
    weights, ids, counts = route_op(logits, c.top_k, c.renormalize_topk)
    routed = experts(flat, expert_ids=ids, routing_weights=weights)
    if router_mask is None:
        probabilities = logits.softmax(-1).sum(0)
    else:
        counts, probabilities = masked_summaries(logits, ids, router_mask)
    return routed.reshape_as(hidden), counts, probabilities
