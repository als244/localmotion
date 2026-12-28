"""Bounded linear head for sparse teacher distributions.

The teacher has K entries per position. The student always normalizes over
the complete vocabulary. Only unit loss gradients survive the row loop.
"""

import torch
from mlops.dispatch import logical_costs
from mlops.dispatch.context import weight_gradient_dtype
from mlops.dispatch.costs import flop_formula
from mlops.kernels.matmul import add_product_
from mlops.kernels.router import (
    router_input_gradient,
    router_logits,
    router_weight_gradient,
)

from localmotion_workloads.models.decoder.heads import TARGET_LOGIT_BYTES


def _negative_entropy(labels, q):
    """Sum q log(q) per class, including repeated IDs, in fixed top-k storage."""
    ordered, perm = labels.sort(dim=1)
    # A row has at most K groups. Empty bins contribute xlogy(0, 0) = 0.
    # Unlike unique(), the intermediate shapes never depend on the input IDs.
    changes = ordered[:, 1:] != ordered[:, :-1]
    groups = torch.nn.functional.pad(changes, (1, 0)).cumsum(dim=1)
    totals = torch.zeros_like(q).scatter_add_(1, groups, q.gather(1, perm))
    return torch.special.xlogy(totals, totals).sum(dim=1)


def _chunk(x, weight, a, b, scale, fp32, cap, ids, probs, coeff, temp, kl, training):
    logits = router_logits(x, weight) if fp32 else x @ weight.T
    reduced = None
    if a is not None:
        reduced = x @ a.T
        logits.add_((reduced @ b.T).mul_(scale))
    logits = logits.float()
    if cap is not None:
        norm = logits.div_(cap).tanh_()
        logits = cap * norm
    # The projection is private to this chunk. The custom backward saves
    # completed gradients, so its logits can become log probabilities, then dZ.
    logits.div_(temp)
    logp = torch.log_softmax(logits, dim=-1, out=logits)
    labels = ids.long()
    mass = probs.sum(-1, keepdim=True)
    q = probs / torch.where(mass > 0, mass, 1.0)
    score = -(q * logp.gather(1, labels)).sum(dim=1)
    if kl and labels.size(1) > 1:
        score.add_(_negative_entropy(labels, q))
    loss = (score * coeff).sum() * (temp * temp)
    if not training:
        return loss, None, None
    dz = logp.exp_().scatter_add_(1, labels, -q).mul_(coeff[:, None] * temp)
    if cap is not None:
        dz.mul_(norm.square_().neg_().add_(1.0))
        del norm
    return loss, dz if fp32 else dz.to(x.dtype), reduced


@torch.library.custom_op(
    "localmotion_models::sparse_teacher_head",
    mutates_args=(),
    schema=(
        "(Tensor hidden, Tensor weight, Tensor? a, Tensor? b, Tensor ids, "
        "Tensor probs, Tensor coeff, float temp, bool kl, float scale, "
        "bool fp32, float? cap, SymInt chunk, ScalarType? grad_dtype, "
        "bool[] needs) -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _head(
    hidden,
    weight,
    a,
    b,
    ids,
    probs,
    coeff,
    temp,
    kl,
    scale,
    fp32,
    cap,
    chunk,
    grad_dtype,
    needs,
):
    loss, dx, dw, da, db = _allocate(
        hidden,
        weight,
        a,
        b,
        ids,
        probs,
        coeff,
        temp,
        kl,
        scale,
        fp32,
        cap,
        chunk,
        grad_dtype,
        needs,
    )
    loss.zero_()
    for grad in (dw, da, db):
        if grad is not None:
            grad.zero_()
    for start in range(0, len(hidden), chunk):
        rows = slice(start, start + chunk)
        x = hidden[rows]
        value, dz, reduced = _chunk(
            x,
            weight,
            a,
            b,
            scale,
            fp32,
            cap,
            ids[rows],
            probs[rows],
            coeff[rows],
            temp,
            kl,
            any(needs),
        )
        loss.add_(value)
        if dw is not None:
            if fp32 and dw.dtype == torch.float32:
                router_weight_gradient(dz, x, dw.dtype, accumulator=dw)
            elif fp32:
                dw.add_(router_weight_gradient(dz, x, dw.dtype))
            else:
                add_product_(dw, dz.T, x)
        if dx is not None:
            dx[rows].copy_(
                router_input_gradient(dz, weight, x) if fp32 else dz @ weight
            )
        if a is not None and dz is not None:
            du = dz.to(x.dtype) * scale
            if db is not None:
                add_product_(db, du.T, reduced)
            if da is not None or dx is not None:
                dr = du @ b
                if da is not None:
                    add_product_(da, dr.T, x)
                if dx is not None:
                    dx[rows].add_(dr @ a)
            del du
        del dz
    return loss, dx, dw, da, db


@_head.register_fake
def _allocate(
    hidden,
    weight,
    a,
    b,
    ids,
    probs,
    coeff,
    temp,
    kl,
    scale,
    fp32,
    cap,
    chunk,
    grad_dtype,
    needs,
):
    return (
        hidden.new_empty((), dtype=torch.float32),
        *(
            torch.empty_like(value, dtype=grad_dtype if i else hidden.dtype)
            if needs[i]
            else None
            for i, value in enumerate((hidden, weight, a, b))
        ),
    )


def _setup(ctx, inputs, output):
    ctx.other_inputs = len(inputs) - 4
    ctx.save_for_backward(*output[1:])
    ctx.mark_non_differentiable(*(t for t in output[1:] if t is not None))
    ctx.set_materialize_grads(False)


def _backward(ctx, grad, *unused):
    scaled = tuple(
        None if t is None or grad is None else t * grad.to(t.dtype)
        for t in ctx.saved_tensors
    )
    return (*scaled, *([None] * ctx.other_inputs))


_head.register_autograd(_backward, setup_context=_setup)
torch.ops.localmotion_models.sparse_teacher_head.default.retain_for_backward = True


@flop_formula(_head)
def _cost(
    hidden,
    weight,
    a,
    b,
    ids,
    probs,
    coeff,
    temp,
    kl,
    scale,
    fp32,
    cap,
    chunk,
    grad_dtype,
    needs,
    **kwargs,
):
    base = logical_costs.head_objective(
        hidden,
        weight,
        coeff,
        lora_a=a,
        lora_b=b,
        inputs=(ids, probs),
        logit_softcap=cap,
        need_hidden_grad=needs[0],
        need_head_grad=needs[1],
        need_lora_a_grad=needs[2],
        need_lora_b_grad=needs[3],
        weight_grad_dtype=grad_dtype,
    )
    return base.logical_flops + ids.numel() * (7 if kl else 5)


def distill(
    hidden, head, ids, probs, mask, weights, temperature, mode, *, chunk_size=None
):
    """Apply fixed teacher probabilities with a temperature-scaled student."""
    if getattr(head, "splits", None):
        raise ValueError("kl_distill does not support split head adapters")
    if getattr(head, "bias", None) is not None:
        raise ValueError("kl_distill requires a bias-free vocabulary projection")
    x = hidden.reshape(-1, head.in_features)
    w = head.weight
    fp32 = getattr(head, "fp32_projection", False)
    if not fp32:
        w = w.to(x.dtype)
    a = b = None
    scale = 1.0
    if hasattr(head, "lora_config"):
        a, b = head.lora_a.to(x.dtype), head.lora_b.to(x.dtype)
        scale = float(head.lora_config.scale)
    needs = [
        torch.is_grad_enabled() and t is not None and t.requires_grad
        for t in (x, w, a, b)
    ]
    # Large K can make the sort keys, indices, groups and probability
    # buffers larger than the FP32 projection. Size chunks for both.
    row_bytes = max(
        4 * head.out_features, (48 if mode == "forward_kl" else 20) * ids.size(-1)
    )
    chunk = chunk_size or max(1, TARGET_LOGIT_BYTES // row_bytes)
    loss, *_ = _head(
        x,
        w,
        a,
        b,
        ids.flatten(0, -2),
        probs.flatten(0, -2),
        torch.where(mask, weights, 0.0).reshape(-1),
        float(temperature),
        mode == "forward_kl",
        scale,
        fp32,
        getattr(head, "logit_softcap", None),
        chunk,
        weight_gradient_dtype(),
        needs,
    )
    return loss
