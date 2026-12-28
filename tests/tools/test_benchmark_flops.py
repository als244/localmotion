"""Check model-work formulas against explicit masks and known contractions."""

import math
import re

import pytest

from tools.benchmark_flops import (
    BENCHMARKS,
    ULTRACHAT,
    Work,
    causal_pairs,
    model_work,
    rates,
    sparse_pairs,
    update,
)


@pytest.mark.parametrize("window", [None, 1, 3, 7, 1024])
def test_causal_attention_never_counts_future_or_cross_document_pairs(window):
    lengths = (2, 7, 9)
    work = Work(lengths)
    work.attention(16, True, window=window)
    pairs = sum(
        k <= q and (window is None or q - k < window)
        for n in lengths
        for q in range(n)
        for k in range(n)
    )
    assert work.flops["attention"] == 12 * 16 * pairs
    assert sum(map(causal_pairs, ULTRACHAT)) == 38_725_221


@pytest.mark.parametrize("n", [1, 3, 4, 2047, 2048, 2049, 2051, 2052, 32768, 262144])
def test_sparse_attention_counts_full_blocks_and_partial_tail(n):
    pools = tokens = 0
    for t in range(1, n + 1):
        complete, tail = divmod(t, 4)
        pools += complete
        tokens += min(512, complete) * 4 + tail
    assert sparse_pairs(n, 4, 2048) == (pools, tokens)


def test_shared_expert_adapters_separate_storage_from_routed_work():
    work = Work((100,))
    work.experts(2048, 512, 8, 256, 2, True)
    assert work.adapter_parameters == 3 * 32 * (2048 + 256 * 512)
    assert work.flops["adapters"] == 6 * 100 * 3 * 32 * (2048 + 8 * 512)
    assert work.flops["experts"] == 4 * 100 * 8 * 3 * 2048 * 512


def test_qwen3_pretraining_matches_active_weights_and_triangle():
    # Each block has Q, O, two smaller KV maps, a router and eight SwiGLU experts.
    weights = 48 * 2048 * (4096 + 4096 + 512 + 512 + 128 + 8 * 3 * 768)
    weights += 2048 * 151936
    n, batch = 4096, 512
    work = model_work("Qwen3-30B-A3B", "Pretraining", (n,) * batch)
    expected = 6 * batch * n * (weights + 48 * 32 * 128 * (n + 1))
    assert sum(work.flops.values()) == expected


@pytest.mark.parametrize(
    "plot,model,training,lengths",
    [
        ("qwen3-30b-8xh100", "Qwen3-30B-A3B", "Pretraining", (4096,) * 512),
        ("qwen35-9b-h100", "Qwen3.5-9B", "Full Finetune", (8192,) * 8),
        ("qwen35-9b-rtx5090", "Qwen3.5-9B", "Full Finetune", (8192,) * 8),
        ("qwen35-35b-h100", "Qwen3.5-35B-A3B", "LoRA", (8192,) * 8),
        ("qwen35-35b-rtx5090", "Qwen3.5-35B-A3B", "LoRA", (8192,) * 8),
    ],
)
def test_frontier_tflops_at_each_throughput_tick(plot, model, training, lengths):
    # The y axis already gives tokens/s per GPU. Attention resets at each window.
    work = model_work(model, training, lengths)
    flops_per_token = sum(work.flops.values()) / sum(lengths)
    svg = (BENCHMARKS.parent / "assets" / f"frontier-{plot}.svg").read_text()
    # Matplotlib preserves each label as a comment before its glyph paths.
    ticks = re.findall(r'<g id="ytick_\d+">.*?<!-- ([\d,]+) -->', svg, re.S)
    rates = [int(tick.replace(",", "")) for tick in ticks]
    labels = re.findall(r'<g id="tflops-(\d+)">\s*<!-- (\d+) -->', svg)
    assert rates and [(int(rate), int(value)) for rate, value in labels] == [
        (rate, round(rate * flops_per_token / 1e12)) for rate in rates
    ]
    assert svg.count("<!-- TFLOPS -->") == len(rates)


def test_qwen35_lora_packed_update_matches_active_matrices():
    # Reconstruct from the H100 Runtime weight shapes and the UltraChat batch.
    # 30 DeltaNet blocks, 10 GQA blocks, 8 routed and 1 shared expert per token.
    work = model_work("Qwen3.5-35B-A3B", "LoRA", ULTRACHAT)
    assert (len(ULTRACHAT), sum(ULTRACHAT), max(ULTRACHAT)) == (64, 65_201, 2064)
    base = 2048 * (
        30 * (12288 + 64 + 4096)
        + 10 * (8192 + 512 + 512 + 4096)
        + 40 * (9 * 3 * 512 + 256 + 1)
        + 248320
    )
    # Remove unused routed B (gate/up) and A (down) from the stored factors.
    adapters = 553_451_520 - 40 * (256 - 8) * 3 * 512 * 32
    # Frozen embeddings need no gradient through the first input projections.
    matrix = 4 * base + 6 * adapters - 2 * 2048 * (12288 + 64 + 128)
    recurrence = 30 * 32 * 128 * 128 * 18
    conv = 4 * 30 * 8192 * (4 * 65_201 - 6 * 64)
    attention = 12 * 10 * 4096 * 38_725_221
    expected = (matrix + recurrence) * 65_201 + conv + attention
    assert sum(work.flops.values()) == expected == 828_321_090_273_280


def test_only_one_of_ten_sparse_layers_backpropagates_in_last_two():
    n = 131072
    work = model_work("Qwen4-35B-A3B", "Last two blocks", (n,))
    pools, tokens = sparse_pairs(n, 4, 2048)
    assert work.flops["attention"] == (9 * 4 + 12) * 16 * 256 * tokens
    assert work.flops["index"] == 10 * 2 * (n * 2048 * 640 + 4 * 128 * pools)
    assert work.flops["state"] == (29 + 3) * 6 * n * 32 * 128 * 128
    assert work.flops["head"] == 4 * n * 2048 * 248320


def test_cp8_counts_one_complete_causal_sequence_and_frozen_indexers():
    n = 1 << 20
    dense = model_work("Qwen3.6-35B-A3B", "Full Finetune", (n,))
    assert dense.flops["attention"] == 12 * 10 * 4096 * causal_pairs(n)
    sparse = model_work("Qwen4-35B-A3B", "Full Finetune", (n,))
    pools, tokens = sparse_pairs(n, 4, 2048)
    assert sparse.flops["attention"] == 12 * 10 * 4096 * tokens
    assert sparse.flops["index"] == 2 * 10 * (n * 2048 * 640 + 4 * 128 * pools)


def test_recurrent_layers_and_absorbed_latent_attention():
    n = 32768
    ink = model_work("Inkling-2-Mini", "LoRA", (n,))
    pairs = 40 * sum(min(t, 1024) for t in range(1, n + 1)) + 8 * causal_pairs(n)
    assert ink.flops["attention"] == 12 * 24 * 128 * pairs
    glm = model_work("GLM-5.3-Flash", "LoRA", (n,))
    assert glm.flops["attention"] == 12 * 11 * 64 * 512 * sparse_pairs(n, 4, 2048)[1]
    assert glm.flops["state"] == 18 * 34 * n * 64 * 128 * 128


def test_benchmark_model_rates_match_each_trace():
    markdown = BENCHMARKS.read_text()
    computed = [rate for _, _, rate in rates(markdown)]
    assert len(computed) == markdown.count('/runtime.html">Runtime</a>') > 0
    assert all(math.isfinite(rate) and rate > 0 for rate in computed)
    assert update(markdown, computed) == markdown
