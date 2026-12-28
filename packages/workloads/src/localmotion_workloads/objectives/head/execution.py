"""Bind token formulas to an ordinary or a one-pass bounded output head."""

from mlops.objectives import clipped_policy, cross_entropy


def logprobs(evaluated):
    """Prediction-only calls need no gradient seeds."""
    if "logprobs" in evaluated:
        return evaluated["logprobs"].float()
    from localmotion_workloads.models.decoder.heads import target_logprobs

    return target_logprobs(
        evaluated["head_hidden"], evaluated["head"], evaluated["head_targets"]
    )


def loss(evaluated, loss_inputs, loss_params, *, policy):
    """Reduce the objective inside each head chunk before discarding logits."""
    inputs = [
        loss_inputs["response_mask" if policy else "loss_mask"],
        loss_inputs["weights"],
    ]
    controls = []
    name = "clipped_policy" if policy else "cross_entropy"
    if policy:
        inputs.extend((loss_inputs["old_logprobs"], loss_inputs["advantages"]))
        controls.append(loss_params["clip_ratio"])
        if "reference_logprobs" in loss_inputs:
            inputs.append(loss_inputs["reference_logprobs"])
            controls.append(loss_params["reference_beta"])
    if "head" in evaluated and hasattr(evaluated["head"], "objective"):
        return evaluated["head"].objective(
            evaluated["head_hidden"],
            evaluated["head_targets"],
            objective=name,
            inputs=inputs,
            controls=controls,
        )
    # Packed decoder registration checks its bounded head at construction.
    # Standalone logprob components and ordinary reference heads can supply
    # differentiable predictions to this same token formula.
    current = logprobs(evaluated)
    if policy:
        loss = clipped_policy(
            current,
            *inputs[:4],
            controls[0],
            reference_logprobs=inputs[4] if len(inputs) == 5 else None,
            reference_beta=controls[1] if len(controls) == 2 else None,
        )
    else:
        loss = cross_entropy(current, *inputs)
    return loss, current


def accuracy(evaluated, mask):
    """Count supervised top-1 decisions while one vocabulary chunk is live."""
    import torch

    from localmotion_workloads.models.decoder.heads import TARGET_LOGIT_BYTES

    if "head" not in evaluated:
        raise ValueError("accuracy needs a model exposing its vocabulary head")
    head = evaluated["head"]
    hidden = evaluated["head_hidden"].reshape(-1, head.in_features)
    rows = max(1, TARGET_LOGIT_BYTES // (4 * head.out_features))
    targets = evaluated["head_targets"].reshape(-1)
    valid = mask.reshape(-1)
    correct = torch.zeros((), device=hidden.device, dtype=torch.int64)
    for start in range(0, len(hidden), rows):
        chunk = slice(start, start + rows)
        best = head(hidden[chunk]).argmax(-1)
        correct = correct + ((best == targets[chunk]) & valid[chunk]).sum()
    return {"top1_correct": correct, "valid_tokens": valid.sum()}


def sequence_nll(evaluated, mask, offsets):
    """Sum unweighted target NLL per example, excluding padding and masked rows."""
    import torch

    values = torch.where(mask, -logprobs(evaluated), 0.0)
    if offsets is None:
        return values.reshape(len(values), -1).sum(-1)
    # FP64 prefixes avoid cancellation for short examples late in a long pack.
    prefix = torch.nn.functional.pad(
        values.flatten().cumsum(0, dtype=torch.float64), (1, 0)
    )
    return prefix.index_select(0, offsets.long()).diff().float()
