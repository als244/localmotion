"""Compute useful model TFLOP/s/GPU for the traced README updates on CPU.

Run `python -m tools.benchmark_flops` to audit the table or add `--write`
to update its rates. See tools/README.md for conventions and exclusions.
"""

import argparse
import base64
import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from localmotion_workloads.models.families.glm.glm53_flash.config import PRESETS as GLM
from localmotion_workloads.models.families.inkling2_mini.config import (
    PRESETS as INKLING,
)
from localmotion_workloads.models.families.qwen.qwen3moe.config import PRESETS as Q3
from localmotion_workloads.models.families.qwen.qwen4moe.config import PRESETS as Q4
from localmotion_workloads.models.families.qwen.qwen35.config import PRESETS as DENSE
from localmotion_workloads.models.families.qwen.qwen35moe.config import PRESETS as MOE

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "Qwen3.8-2.4T-A95B-FP8": MOE["2.4t-a95b"],
    "Qwen3.5-397B-A17B": MOE["397b-a17b"],
    "Qwen3-30B-A3B": Q3["30b-a3b"],
    "Qwen3.6-35B-A3B": MOE["35b-a3b"],
    "Qwen3.5-35B-A3B": MOE["35b-a3b"],
    "Qwen3.5-9B": DENSE["9b"],
    "Qwen3.6-27B": DENSE["27b"],
    "Qwen4-35B-A3B": Q4["35b-a3b"],
    "GLM-5.3-Flash": GLM["published"],
    "Inkling-2-Mini": INKLING["published"],
}
RANK = 32

# Decoder lengths of update 2 from ConversationBatches, after next-token shift.
# Both 8K UltraChat examples use the same 64 conversations. Runtime records
# the total, but the per-document lengths are needed for causal attention.
# fmt: off
ULTRACHAT = (
    853, 1442, 607, 418, 1716, 2064, 1016, 1017, 646, 1510,
    1251, 654, 994, 940, 809, 1076, 920, 1059, 745, 579,
    1442, 312, 1933, 1488, 1804, 1039, 780, 479, 559, 906,
    706, 1098, 529, 1185, 643, 550, 670, 1648, 870, 1310,
    910, 1149, 855, 1301, 1199, 929, 1719, 815, 1481, 806,
    490, 1386, 717, 471, 1508, 895, 827, 1480, 1200, 451,
    787, 508, 1480, 1570,
)
# fmt: on


def causal_pairs(n, window=None):
    """Count visible pairs, including the current token in the window."""
    tail = 0 if window is None else max(0, n - window)
    return (n * (n + 1) - tail * (tail + 1)) // 2


def sparse_pairs(n, pool, budget):
    """Return index dot products and selected token pairs for one document."""

    def complete(length):
        # Query t (one-based) sees floor(t / pool) completed pools.
        q = length // pool
        return q * (length + 1) - pool * q * (q + 1) // 2

    # Limit complete pools to budget/pool. Keep the unpooled causal tail.
    dropped = pool * complete(max(0, n - budget))
    return complete(n), causal_pairs(n) - dropped


@dataclass
class Work:
    lengths: tuple[int, ...]
    flops: Counter = field(default_factory=Counter)
    adapter_parameters: int = 0

    def matrix(self, weights, passes, category="projections"):
        # One multiply-add per weight and row per required product (Y, dX, dW).
        self.flops[category] += 2 * weights * sum(self.lengths) * passes

    def adapter(self, inputs, outputs, *, dx=True, repeats=1, stored=None):
        # LoRA A needs dX only if the input has trainable ancestors. B always
        # propagates through A. Weight tying changes storage, not compute.
        self.matrix(RANK * inputs * repeats, 2 + dx, "adapters")
        self.matrix(RANK * outputs * repeats, 3, "adapters")
        self.adapter_parameters += RANK * (
            inputs + outputs if stored is None else stored
        )

    def attention(self, width, backward, *, window=None, selection=None):
        # Both QK^T and PV, plus dQ, dK, dP and dV in differentiable layers.
        if selection is None:
            pairs = sum(causal_pairs(n, window) for n in self.lengths)
        else:
            pool, budget, index_width = selection
            counts = [sparse_pairs(n, pool, budget) for n in self.lengths]
            self.flops["index"] += 2 * index_width * sum(i for i, _ in counts)
            pairs = sum(p for _, p in counts)
        self.flops["attention"] += 4 * width * pairs * (3 if backward else 1)

    def delta(self, heads, key, value, backward):
        # Logical recurrence: predict from state, apply rank-one update, read.
        self.matrix(3 * heads * key * value, 3 if backward else 1, "state")

    def conv(self, channels, taps, passes, dilation=1):
        pairs = sum(max(n - j * dilation, 0) for n in self.lengths for j in range(taps))
        self.flops["conv"] += 2 * channels * passes * pairs

    def experts(self, d, inner, active, bank, passes, lora, *, repeats=1):
        self.matrix(3 * d * inner * active * repeats, passes, "experts")
        if lora:
            # Gate/up A and down B each run on the token axis. Gate/up B
            # and down A run on the routed axis, once per selected expert.
            self.adapter(
                2 * d + active * inner,
                2 * active * inner + d,
                repeats=repeats,
                stored=3 * (d + bank * inner),
            )


def qwen(work, c, training):
    lora = training == "LoRA"
    partial = training == "Last two blocks"
    full = not (partial or lora)
    d = c.d_model
    hc = getattr(c, "hc_count", 0)
    interval = c.full_attention_interval
    for i in range(c.n_layers):
        backward = not partial or i >= c.n_layers - 2
        train = backward and not lora
        passes = 1 + backward + train
        # The first adapter consumes frozen embeddings. In full training the
        # embedding needs gradients. The last-two recipe trains its input norms.
        dx = backward and (not lora or i > 0)
        if hc:
            stream = hc * d
            mix = stream * (2 * c.hc_lowrank + hc)
            work.matrix(mix, 1 + dx + train)
            work.matrix(mix, passes)
            if i + 1 in c.ple_layer_ids:
                # Frozen Engram lookup. The gate connects the convolution
                # to hidden states, but the lookup has no input gradient.
                work.matrix(c.ple_embed_dim * (stream + d), 1 + train)
                work.conv(stream, c.ple_conv_kernel_size, passes, c.ngram_size)
        if (i + 1) % interval:
            key = c.lin_k_heads * c.lin_k_head_dim
            val = c.lin_v_heads * c.lin_v_head_dim
            qkvz = 2 * (key + val)
            work.matrix(d * (qkvz + 2 * c.lin_v_heads), 1 + dx + train)
            work.matrix(val * d, passes)
            if lora:
                work.adapter(4 * d, qkvz, dx=dx)
                work.adapter(val, d)
            work.conv(2 * key + val, c.lin_conv_kernel, passes)
            work.delta(c.lin_v_heads, c.lin_k_head_dim, c.lin_v_head_dim, backward)
        else:
            q = c.n_heads * c.head_dim
            kv = c.n_kv_heads * c.head_dim
            qkv = (1 + getattr(c, "attention_gate", True)) * q + 2 * kv
            work.matrix(d * qkv, 1 + dx + train)
            work.matrix(q * d, passes)
            if lora:
                work.adapter(3 * d, qkv, dx=dx)
                work.adapter(q, d)
            selection = None
            if hc:
                index = c.indexer_n_heads * c.indexer_head_dim
                work.matrix(d * (index + c.indexer_head_dim), 1, "index")
                selection = c.indexer_compress_ratio, c.indexer_budget, index
            work.attention(q, backward, selection=selection)
        if hasattr(c, "n_experts"):
            work.experts(d, c.d_ff_expert, c.top_k, c.n_experts, passes, lora)
            # Last-two tuning freezes the router but propagates its input gradient.
            work.matrix(d * c.n_experts, 1 + backward + full)
            if c.d_ff_shared:
                work.experts(d, c.d_ff_shared, 1, 1, passes, lora)
                work.matrix(d, passes)
        else:
            work.experts(d, c.d_ff, 1, 1, passes, lora)
    if hc:
        work.matrix(2 * hc * d * c.hc_lowrank, 2 + full)
    work.matrix(d * c.vocab_size, 2 + full, "head")


def glm(work, c):
    d = c.hidden_size
    h, key = c.linear_num_heads, c.linear_head_dim
    width = h * key
    latent, query = c.kv_lora_rank, c.q_lora_rank
    q, v = (
        c.num_attention_heads * c.qk_nope_head_dim,
        c.num_attention_heads * c.v_head_dim,
    )
    for i, layer in enumerate(c.layer_types):
        dx = i > 0
        streams = c.hc_mult
        work.matrix(streams**2 * (streams + 2) * d, 3 + dx)
        if layer == "linear_attention":
            # Q/K/V, beta, two low-rank gates, output.
            work.matrix(d * (3 * width + h) + 2 * key * (d + width), 1 + dx)
            work.matrix(width * d, 2)
            work.adapter(3 * d, 3 * width, dx=dx)
            work.adapter(width, d)
            work.delta(h, key, key, True)
            work.conv(3 * width, c.linear_conv_kernel_dim, 2)
        else:
            # Absorb K into Q and V into the output. Attention uses latent
            # width on every query head. Selection has no backward pass.
            work.matrix(d * (query + latent) + query * q + latent * (q + v) + v * d, 2)
            work.adapter(2 * d + v, query + latent + d)
            index = c.index_n_heads * c.index_head_dim
            work.matrix(
                query * index + d * (2 * c.index_head_dim + c.index_n_heads), 1, "index"
            )
            work.attention(
                c.num_attention_heads * latent,
                True,
                selection=(c.index_kpool, c.index_topk, index),
            )
        if i < c.first_k_dense_replace:
            work.experts(d, c.intermediate_size, 1, 1, 2, True)
        else:
            work.matrix(d * c.num_local_experts, 2)
            work.experts(
                d,
                c.moe_intermediate_size,
                c.num_experts_per_tok,
                c.num_local_experts,
                2,
                True,
            )
            work.experts(d, c.n_shared_experts * c.moe_intermediate_size, 1, 1, 2, True)
    work.matrix(c.vocab_size * d, 2, "head")


def inkling(work, c):
    d = c.d_model
    q = c.n_heads * c.head_dim
    kv = c.n_kv_heads * c.head_dim
    rel = c.n_heads * c.d_rel
    for i in range(c.n_layers):
        repeats = c.passes if c.core_start <= i < c.core_end else 1
        local = i in c.local_layer_ids
        dx = i > 0
        # Query, gate, K, V, relative features and one sink logit per head.
        outputs = 2 * q + 2 * kv + rel
        work.matrix(d * (outputs + c.n_heads), repeats * (1 + dx))
        work.adapter(5 * d, outputs, dx=dx, repeats=repeats)
        work.matrix(q * d + rel * (c.window if local else c.rel_extent), 2 * repeats)
        work.adapter(q, d, repeats=repeats)
        work.matrix(d * c.n_experts, 2 * repeats)
        work.experts(d, c.d_ff_expert, c.top_k, c.n_experts, 2, True, repeats=repeats)
        # Four cross-pass controllers, used after the first pass only.
        work.matrix(4 * (2 * d + d + d) * c.gate_rank, 2 * (repeats - 1))
        if not local:
            work.matrix(2 * d * c.n_kv_heads * c.conv_kernel, 2 * repeats)
        for _ in range(repeats):
            work.conv(2 * d, c.conv_kernel, 2)
            work.conv(2 * kv, c.conv_kernel, 2 if local else 3)
            work.attention(q, True, window=c.window if local else None)
    work.matrix(c.vocab_size * d, 2, "head")


def model_work(name, training, lengths):
    c = MODELS[name]
    work = Work(lengths)
    if training == "Decoder Finetune" and name != "Qwen4-35B-A3B":
        raise ValueError(f"Unknown decoder training configuration for {name}")
    if training not in {
        "Pretraining",
        "Full Finetune",
        "Decoder Finetune",
        "LoRA",
        "Last two blocks",
    }:
        raise ValueError(f"Unknown training mode {training}")
    if name.startswith("Qwen"):
        qwen(work, c, training)
    elif training != "LoRA":
        raise ValueError(f"Only LoRA is benchmarked for {name}")
    elif name == "GLM-5.3-Flash":
        glm(work, c)
    else:
        inkling(work, c)
    return work


def read_runtime(path):
    match = re.search(
        rb'<script id="data"([^>]*)>(.*?)</script>', path.read_bytes(), re.S
    )
    tag, body = match.groups()
    if b'data-encoding="gzip"' in tag:
        body = gzip.decompress(base64.b64decode(body))
    data = json.loads(body)
    (invocation,) = [
        row["values"] for row in data["rows"] if row["kind"] == "invocation"
    ]
    return (invocation, data["views"][0]["data"]["summary"], data["parameter_summary"])


def traced_work(model, training, gpus, length, batch, path):
    inv, summary, params = read_runtime(path)
    tokens = inv["batch_tokens"]
    if inv["batch_configuration"]["max_sequence_length"] != length:
        raise ValueError(f"Sequence length disagrees with {path}")
    if tokens == batch and batch % length == 0:
        lengths = (length,) * (batch // length)
    elif model in {"Qwen3.5-9B", "Qwen3.5-35B-A3B"} and (
        length,
        batch,
        inv["invocation"],
        tokens,
    ) == (8192, 65536, 2, sum(ULTRACHAT)):
        lengths = ULTRACHAT
    else:
        raise ValueError(f"Need actual document lengths for {path}")
    work = model_work(model, training, lengths)
    if training == "LoRA":
        if work.adapter_parameters != params["trainable"]:
            raise ValueError(f"LoRA factors disagree with {path}")
    elif training == "Last two blocks":
        if model != "Qwen4-35B-A3B" or params["trainable"] != 1_694_831_296:
            raise ValueError(f"Unexpected trainable block selection in {path}")
    elif training == "Decoder Finetune":
        # Qwen4 trains the Engram projections and the routers while keeping
        # the Engram table and the discrete sparse indexers frozen.
        if (params["total"], params["trainable"]) != (55_518_065_792, 35_024_497_280):
            raise ValueError(f"Unexpected trainable decoder selection in {path}")
    elif params["total"] != params["trainable"]:
        raise ValueError(f"Expected all parameters trainable in {path}")
    gpu_seconds = gpus * summary["seconds"]
    if abs(tokens / gpu_seconds - summary["tokens_per_second_per_gpu"]) > 1e-5:
        raise ValueError(f"GPU count or elapsed time disagrees with {path}")
    return work, gpu_seconds


def token_count(label):
    return int(label[:-1]) * {"K": 1 << 10, "M": 1 << 20}[label[-1]]


def rates(readme):
    """Yield the model work and rates in display order, including each subrow."""
    for table in re.findall(r"<table>.*?</table>", readme, re.S):
        for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
            runtime = re.search(r'/reports/([\w-]+)/runtime.html"', row)
            if not runtime:
                continue
            if match := re.search(r"<strong>([^<]+)</strong><br />([^<]+)", row):
                model, training = match.groups()
                gpus = int(re.search(r">(\d+) \u00d7 ", row)[1])
            if match := re.search(r">(\d+[KM]) / (\d+[KM])<", row):
                length, batch = map(token_count, match.groups())
            slug = runtime[1]
            path = ROOT / "docs/_extra/reports" / slug / "runtime.html"
            work, gpu_seconds = traced_work(model, training, gpus, length, batch, path)
            if f"<strong>{sum(work.lengths) / gpu_seconds:,.0f}</strong>" not in row:
                raise ValueError(f"README throughput differs from {slug}")
            yield slug, work, sum(work.flops.values()) / (1e12 * gpu_seconds)


def update(readme, values):
    # Keep the hand-formatted table, its rowspans and all links intact.
    it = iter(values)
    output = re.sub(
        r'(<strong>[\d,]+</strong></td><td align="right">)[\d.]+</td>',
        lambda m: f"{m[1]}{next(it):.1f}</td>",
        readme,
    )
    if next(it, None) is not None:
        raise ValueError("Missing TFLOP/s/GPU cell")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = ROOT / "README.md"
    readme = path.read_text()
    values = []
    print("report,tokens,model_flops_per_update,tflops_per_gpu")
    for slug, work, rate in rates(readme):
        values.append(rate)
        print(f"{slug},{sum(work.lengths)},{sum(work.flops.values())},{rate:.4f}")
    expected = update(readme, values)
    if args.write:
        path.write_text(expected)
    elif expected != readme:
        raise SystemExit("Stale TFLOP/s/GPU column. Run with --write to update it.")


if __name__ == "__main__":
    main()
