"""Bound the eager reference's scores and activations for one long document."""

import math
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


def replay(fn, *inputs):
    if torch.is_grad_enabled():
        return checkpoint(fn, *inputs, use_reentrant=False, preserve_rng_state=False)
    return fn(*inputs)


def delta_tiles(
    provider,
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    **kwargs,
):
    state = initial_state
    outputs = []
    tiles = zip(
        *(x.split(512, dim=1) for x in (query, key, value, g, beta)), strict=True
    )
    primitive = partial(provider, output_final_state=True, **kwargs)

    def step(q, k, v, decay, rate, prior):
        return primitive(q, k, v, decay, rate, initial_state=prior)

    for q, k, v, decay, rate in tiles:
        output, state = replay(step, q, k, v, decay, rate, state)
        outputs.append(output)
    return torch.cat(outputs, dim=1), state if output_final_state else None


def delta_scope():
    return patch.object(
        hf,
        "torch_chunk_gated_delta_rule",
        partial(delta_tiles, hf.torch_chunk_gated_delta_rule),
    )


@torch.no_grad()
def selections(indexer, hidden, cos, sin, mask, tile):
    ratio, dim = indexer.compress_ratio, indexer.index_head_dim
    q, k = indexer.index_qk_proj(hidden).split(
        [indexer.index_n_heads * dim, dim], dim=-1
    )
    q = hf.apply_rotary_pos_emb(
        indexer.q_layernorm(q.unflatten(-1, (-1, dim))),
        cos=cos,
        sin=sin,
        unsqueeze_dim=2,
    )
    # This harness passes one unpadded document. The upstream groups start at zero.
    n = hidden.size(1)
    k = (
        F.pad(k, (0, 0, 0, -n % ratio))
        .unflatten(1, (-1, ratio))
        .float()
        .mean(2)
        .to(hidden.dtype)
    )
    k = hf.apply_rotary_pos_emb(
        indexer.k_layernorm(k).unsqueeze(2),
        cos=cos[:, ::ratio],
        sin=sin[:, ::ratio],
        unsqueeze_dim=2,
    ).squeeze(2)
    selections = []
    for start in range(0, n, tile):
        stop = min(start + tile, n)
        scores = (
            q[:, start:stop].float() @ k.transpose(1, 2).float()[:, None]
        ).relu().sum(-2) / math.sqrt(dim)
        selections.append(
            hf.select_compression_indices(
                scores, mask[:, : stop + 1], indexer.token_budget, ratio
            )
        )
    return selections


def tiled_attention(
    hidden_states, position_embeddings, attention_mask, *, module, **kwargs
):
    batch, n, _ = hidden_states.shape
    d = module.head_dim
    q, gate = module.q_proj(hidden_states).unflatten(-1, (-1, 2 * d)).chunk(2, -1)
    k = module.k_norm(module.k_proj(hidden_states).unflatten(-1, (-1, d))).transpose(
        1, 2
    )
    v = module.v_proj(hidden_states).unflatten(-1, (-1, d)).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = hf.apply_rotary_pos_emb(module.q_norm(q).transpose(1, 2), k, cos, sin)
    tile = 128
    selected = selections(module.indexer, hidden_states, cos, sin, attention_mask, tile)

    def attend(qi, k, v, indices):
        mask = hf.build_attention_mask_from_topk(module.config, indices, qi, n)
        out, _ = hf.eager_attention_forward(
            module, qi, k, v, mask, scaling=module.scaling
        )
        return out

    out = [
        replay(attend, qi, k, v, idx)
        for qi, idx in zip(q.split(tile, dim=2), selected, strict=True)
    ]
    result = torch.cat(out, dim=1).reshape(batch, n, -1) * gate.flatten(-2).sigmoid()
    return module.o_proj(result), None


def tiled_hyper_connection(xs, *, original):
    def mix(tile):
        mixed, _, gates = original(tile)
        return mixed, gates

    outputs = [replay(mix, tile) for tile in xs.split(512, dim=1)]
    mixed, gates = zip(*outputs, strict=True)
    return torch.cat(mixed, dim=1), xs, torch.cat(gates, dim=1)


def bounded_block(block, x, kwargs):
    # Save each MoE input tile and replay routing and FFNs in backward.
    original = block.mlp.forward

    def moe(xs):
        return torch.cat(
            [replay(original, part) for part in xs.split(512, dim=1)], dim=1
        )

    with ExitStack() as patches:
        patches.enter_context(patch.object(block.mlp, "forward", moe))
        for module in (block.attn_hyper_connection, block.mlp_hyper_connection):
            patches.enter_context(
                patch.object(
                    module,
                    "forward",
                    partial(tiled_hyper_connection, original=module.forward),
                )
            )
        if block.ple is not None:
            original_ple = block.ple.forward

            def ple(*args, **options):
                return replay(partial(original_ple, **options), *args)

            patches.enter_context(patch.object(block.ple, "forward", ple))
        if hasattr(block, "self_attn"):
            patches.enter_context(
                patch.object(
                    block.self_attn,
                    "forward",
                    partial(tiled_attention, module=block.self_attn),
                )
            )
        else:
            patches.enter_context(delta_scope())
        return block(x, **kwargs)
