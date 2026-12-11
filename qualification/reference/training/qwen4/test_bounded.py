"""Long-document reference tiling preserves the upstream forward and VJP."""

import pytest
import torch


@pytest.mark.parametrize("adapters", [None, "per_expert", "shared_outer"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_experts_match_individual_projections(device, adapters):
    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from qualification.reference.training.qwen4.decoder import (
        expert_forward,
        grouped_expert_forward,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(5307)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    def values(*shape):
        return (0.2 * torch.randn(shape, dtype=dtype, device=device)).requires_grad_()

    x = values(24, 64)
    # The fourth expert is empty. Different top-k slots route to the same expert.
    indices = torch.tensor([[0, 2], [1, 0], [2, 1]], device=device).repeat(8, 1)
    probabilities = values(*indices.shape)
    gate_up = values(4, 64, 64)
    down = values(4, 64, 32)
    shared = adapters == "shared_outer"
    factors = (
        dict(
            gate_up_a=values(1, 32, 64) if shared else values(4, 16, 64),
            gate_up_b=values(4, 64, 16),
            down_a=values(4, 16, 32),
            down_b=values(1 if shared else 4, 64, 16),
        )
        if adapters
        else {}
    )
    options = dict(
        gate_up_weight=gate_up,
        down_weight=down,
        activation=torch.nn.functional.silu,
        factors=factors,
    )
    actual, expected = [
        fn(x, indices, probabilities, **options)
        for fn in (grouped_expert_forward, expert_forward)
    ]
    dy = torch.randn_like(x)
    leaves = (x, probabilities, gate_up, down, *factors.values())
    left = torch.autograd.grad(actual, leaves, dy)
    right = torch.autograd.grad(expected, leaves, dy)
    atol = 0.02 if dtype == torch.bfloat16 else 1e-5
    for a, b in zip((actual, *left), (expected, *right), strict=True):
        torch.testing.assert_close(a, b, rtol=atol, atol=atol)


def test_reference_tiles_cross_query_and_recurrent_boundaries():
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from localmotion_workloads.models.catalog import entry
    from localmotion_workloads.models.families.qwen.qwen4moe.config import (
        to_huggingface,
    )
    from qualification.reference.training.qwen4.bounded import bounded_block

    config = hf.Qwen4MoeTextConfig(**to_huggingface(entry("qwen4moe-tiny").config()))
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.use_kernelized_func = False
    torch.manual_seed(1923)
    count = 521
    ids = torch.arange(count).remainder(config.vocab_size)[None, :]
    x = torch.randn(1, count, config.hidden_size * config.hc_count, requires_grad=True)
    positions = torch.arange(count)[None, None].expand(3, 1, -1)
    kwargs = dict(
        position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(config)(x, positions),
        ple_input_ids=ids,
        attention_mask=hf.create_compression_mask(config, x, None),
    )
    dy = torch.randn_like(x)
    for kind in ("linear_attention", "indexed_attention"):
        layer = hf.Qwen4MoeTextDecoderLayer(config, config.layer_types.index(kind))
        # Standalone layers leave expert and decay storage uninitialized.
        with torch.no_grad():
            for p in layer.parameters():
                p.normal_(std=0.05)
        expected = layer(x, **kwargs)
        actual = bounded_block(layer, x, kwargs)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        leaves = (x, *layer.parameters())
        for a, b in zip(
            torch.autograd.grad(actual, leaves, dy, allow_unused=True),
            torch.autograd.grad(expected, leaves, dy, allow_unused=True),
            strict=True,
        ):
            if a is None or b is None:
                assert a is b
            else:
                torch.testing.assert_close(a, b, rtol=1e-3, atol=5e-5)
