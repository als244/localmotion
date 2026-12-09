"""Stream upstream Transformers Qwen4 decoder layers with literal PyTorch LoRA."""

from functools import partial

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from .bounded import bounded_block
from .weights import ShardedEmbedding

PREFIX = "model.language_model."


def linear_with_adapter(x, *, weight, bias, a, b):
    return F.linear(x, weight, bias) + F.linear(F.linear(x, a), b)


def attach_linear(module, a, b):
    module.forward = partial(
        linear_with_adapter, weight=module.weight, bias=module.bias, a=a, b=b
    )


def expert_forward(
    x, indices, probabilities, *, gate_up_weight, down_weight, activation, factors
):
    # Keep indices integer. The sort gives each expert contiguous entries in
    # the original token-major assignment order, including repeated tokens.
    order = indices.flatten().argsort(stable=True)
    counts = indices.flatten().bincount(minlength=gate_up_weight.size(0)).tolist()
    sorted_outputs = []
    gates, downs = gate_up_weight.unbind(0), down_weight.unbind(0)
    adapters = {k: v.unbind(0) for k, v in factors.items()}
    for e, assignments in enumerate(order.split(counts)):
        if not assignments.numel():
            continue
        rows = assignments // indices.size(1)
        inp = x[rows]
        gate_up = F.linear(inp, gates[e])
        if adapters:
            gate_up = gate_up + F.linear(
                F.linear(inp, adapters["gate_up_a"][e]), adapters["gate_up_b"][e]
            )
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = activation(gate) * up
        out = F.linear(hidden, downs[e])
        if adapters:
            out = out + F.linear(
                F.linear(hidden, adapters["down_a"][e]), adapters["down_b"][e]
            )
        sorted_outputs.append(out)
    # The public operation combines top-k slots in FP32 in original slot order.
    dispatched = torch.cat(sorted_outputs)[order.argsort()].view(*indices.shape, -1)
    return (dispatched.float() * probabilities.float().unsqueeze(-1)).sum(1).to(x.dtype)


def grouped_expert_forward(
    x, indices, probabilities, *, gate_up_weight, down_weight, activation, factors
):
    """Use upstream grouped matrix multiplication for the long CUDA reference."""
    from transformers.integrations.moe import _grouped_linear

    routes = indices.flatten()
    order = routes.argsort(stable=True)
    offsets = routes.bincount(minlength=gate_up_weight.size(0)).cumsum(
        0, dtype=torch.int32
    )

    def project(value, bank, prefix):
        base = _grouped_linear(value, bank, offsets)
        if factors:
            low = _grouped_linear(value, factors[prefix + "_a"], offsets)
            base = base + _grouped_linear(low, factors[prefix + "_b"], offsets)
        return base

    rows = x[order // indices.size(1)]
    gate, up = project(rows, gate_up_weight, "gate_up").chunk(2, dim=-1)
    output = project(activation(gate) * up, down_weight, "down")
    dispatched = output[order.argsort()].view(*indices.shape, -1)
    return (dispatched.float() * probabilities.float().unsqueeze(-1)).sum(1).to(x.dtype)


def attach_experts(experts, factors, grouped):
    experts.forward = partial(
        grouped_expert_forward if grouped else expert_forward,
        gate_up_weight=experts.gate_up_proj,
        down_weight=experts.down_proj,
        activation=experts.act_fn,
        factors=factors,
    )


def fp32_router(hidden, *, weight, top_k):
    """The production router's mathematical precision, evaluated with PyTorch."""
    x = hidden.reshape(-1, hidden.shape[-1])
    logits = F.linear(x.float(), weight.float())
    scores, indices = logits.topk(top_k, dim=-1)
    return logits, scores.softmax(dim=-1), indices


def native_parameters(block, params):
    """Map trainable local leaves to upstream tensors while retaining their VJP."""
    values = {}
    for name, value in params.items():
        if name.startswith(("attn_hyper_connection.", "mlp_hyper_connection.", "ple.")):
            values[name] = value
        elif name.startswith("mixer.indexer."):
            values["self_attn." + name.removeprefix("mixer.")] = value
        elif name == "mixer.w_qkvz.weight":
            qkv, z = value.split(
                [
                    block.linear_attn.in_proj_qkv.out_features,
                    block.linear_attn.in_proj_z.out_features,
                ]
            )
            values.update(
                {
                    "linear_attn.in_proj_qkv.weight": qkv,
                    "linear_attn.in_proj_z.weight": z,
                }
            )
        elif name == "mixer.w_ba.weight":
            b, a = value.chunk(2)
            values.update(
                {"linear_attn.in_proj_b.weight": b, "linear_attn.in_proj_a.weight": a}
            )
        elif name == "moe.shared.gate_up.weight":
            gate, up = value.chunk(2)
            values.update(
                {
                    "mlp.shared_expert.gate_proj.weight": gate,
                    "mlp.shared_expert.up_proj.weight": up,
                }
            )
        else:
            upstream = {
                "mixer.w_out.weight": "linear_attn.out_proj.weight",
                "mixer.conv.weight": "linear_attn.conv1d.weight",
                "mixer.lin_norm.weight": "linear_attn.norm.weight",
                "mixer.A_log": "linear_attn.A_log",
                "mixer.dt_bias": "linear_attn.dt_bias",
                "mixer.wq.weight": "self_attn.q_proj.weight",
                "mixer.wk.weight": "self_attn.k_proj.weight",
                "mixer.wv.weight": "self_attn.v_proj.weight",
                "mixer.wo.weight": "self_attn.o_proj.weight",
                "mixer.q_norm.weight": "self_attn.q_norm.weight",
                "mixer.k_norm.weight": "self_attn.k_norm.weight",
                "moe.router.weight": "mlp.gate.weight",
                "moe.experts.gate_up_weight": "mlp.experts.gate_up_proj",
                "moe.experts.down_weight": "mlp.experts.down_proj",
                "moe.shared.down.weight": "mlp.shared_expert.down_proj.weight",
                "moe.shared.gate.weight": "mlp.shared_expert_gate.weight",
            }[name]
            values[upstream] = value
    return values


def layer(
    checkpoint, config, index, parameters, router_dtype="upstream", *, grouped=False
):
    with torch.device("meta"):
        block = hf.Qwen4MoeTextDecoderLayer(config, index)
    prefix = f"{PREFIX}layers.{index}."
    if block.ple is not None:
        block.ple.ple_embedding.ngram_embedding = ShardedEmbedding(
            checkpoint, prefix + "ple.ple_embedding.ngram_embedding."
        )
    checkpoint.configure(block, prefix)
    adapters = any("lora_" in name for name in parameters)
    if parameters and not adapters:
        for path, value in native_parameters(block, parameters).items():
            parent, name = path.rsplit(".", 1)
            owner = block.get_submodule(parent)
            # Slices of a packed master must retain their shared autograd edge.
            delattr(owner, name)
            setattr(owner, name, value)
    if router_dtype == "float32":
        gate = block.mlp.gate
        gate.forward = partial(fp32_router, weight=gate.weight, top_k=gate.top_k)
    if adapters:
        attach_adapters(block, parameters, grouped=grouped)
    elif router_dtype == "float32":
        attach_experts(block.mlp.experts, {}, grouped)
    return partial(evaluate_block, block)


def attach_adapters(block, parameters, *, grouped=False):
    """Attach the rank-16, unit-scale dense and routed reference factors."""
    if hasattr(block, "linear_attn"):
        attention = block.linear_attn
        a = parameters["mixer.w_qkvz.lora_a"]
        b = parameters["mixer.w_qkvz.lora_b"]
        qkv, z = b.split(
            [attention.in_proj_qkv.out_features, attention.in_proj_z.out_features]
        )
        attach_linear(attention.in_proj_qkv, a, qkv)
        attach_linear(attention.in_proj_z, a, z)
        attach_linear(
            attention.out_proj,
            parameters["mixer.w_out.lora_a"],
            parameters["mixer.w_out.lora_b"],
        )
    else:
        for local, upstream in (
            ("wq", "q_proj"),
            ("wk", "k_proj"),
            ("wv", "v_proj"),
            ("wo", "o_proj"),
        ):
            attach_linear(
                getattr(block.self_attn, upstream),
                parameters[f"mixer.{local}.lora_a"],
                parameters[f"mixer.{local}.lora_b"],
            )
    attach_experts(
        block.mlp.experts,
        {
            k: parameters["moe.experts.lora_" + k]
            for k in ("gate_up_a", "gate_up_b", "down_a", "down_b")
        },
        grouped,
    )


def evaluate_block(block, x, **kwargs):
    if x.shape[1] > 4096:
        return bounded_block(block, x, kwargs)
    return block(x, **kwargs)
