"""Published Qwen4 text weights, packed sequences and independent training parity."""

import itertools
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from localmotion.training.components import load_registry
from localmotion_client import LoRA, Model
from localmotion_workloads.components.pretrained import architecture
from localmotion_workloads.models.catalog import build_on_meta, entry, reader
from localmotion_workloads.models.families.qwen.qwen4moe.config import to_huggingface
from localmotion_workloads.models.families.qwen.qwen4moe.ngram import constants


def test_engram_placement_follows_trainability_at_build_time():
    model = build_on_meta("qwen4moe-35b-a3b", "mlops", dtype="bfloat16")
    name = "blocks.1.ple.ple_embedding.ngram_embedding.weight"
    assert model.mapped_parameters == {name: "ssd"}
    model.get_parameter(name).requires_grad_(True)
    assert model.mapped_parameters == {name: "host"}
    model.requires_grad_(False)
    assert model.mapped_parameters == {name: "ssd"}


def test_default_lora_trains_both_routed_expert_projections():
    torch.manual_seed(73)
    settings = Model(
        "qwen4moe",
        config={"preset": "tiny"},
        precision={"compute_dtype": "float32", "lora_dtype": "float32"},
        lora=LoRA(rank=16),
    )
    model = (
        load_registry(["localmotion-workloads"])
        .resolve_model(settings.name, settings=settings)
        .create()
    )
    factors = [
        getattr(block.moe.experts, name)
        for block in model.blocks
        for name in ("lora_gate_up_a", "lora_gate_up_b", "lora_down_a", "lora_down_b")
    ]
    for block in model.blocks:
        assert not block.moe.experts.gate_up_weight.requires_grad
        assert not block.moe.experts.down_weight.requires_grad
    before = [p.detach().clone() for p in factors]
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=0
    )
    tokens = torch.tensor([[7, 9, 3, 7, 9, 2, 4, 5]])
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        logits = model(tokens).flatten(0, 1)
        torch.nn.functional.cross_entropy(
            logits, tokens.roll(-1, -1).flatten()
        ).backward()
        opt.step()
    for parameter, initial in zip(factors, before, strict=True):
        assert parameter.grad is not None and parameter.grad.count_nonzero() > 0
        assert not torch.equal(parameter, initial)


def test_pretrained_overrides_preserve_engram_and_indexer_weight_geometry():
    config = entry("qwen4moe-tiny").config()
    metadata = to_huggingface(config)
    family, resolved = architecture(
        metadata, {"ple_layer_ids": list(config.ple_layer_ids)}
    )
    assert (
        family == "qwen4moe"
        and tuple(resolved["ple_layer_ids"]) == config.ple_layer_ids
    )
    for key in ("ple_embed_dim", "indexer_n_heads", "hc_count"):
        with pytest.raises(ValueError, match=f"checkpoint geometry: {key}"):
            architecture(metadata, {key: 2 * getattr(config, key)})


def test_published_checkpoint_layout():
    directory = Path.home() / "training/models/Qwen4-35B-A3B"
    if not (directory / "model.safetensors.index.json").exists():
        pytest.skip("requires the published Qwen4-35B-A3B checkpoint")
    e = entry("qwen4moe-35b-a3b")
    model = build_on_meta(e.name, "mlops", dtype="bfloat16")
    with reader(e.family)(directory) as checkpoint:
        assert checkpoint.config == e.config()
        used = set()
        for name, destination in model.state_dict().items():
            source = checkpoint.sources(name, checkpoint.config)
            assert source.read(checkpoint.reader, meta=True).shape == destination.shape
            used.update(source.keys)
        unused = set(checkpoint.reader.info) - used
        assert (len(used), len(unused)) == (1102, 364)
        assert sum("visual" in k for k in unused) == 333
        assert sum("mtp" in k for k in unused) == 31
        prefix = "blocks.1.ple.ple_embedding."
        for name, values in constants(checkpoint.config, 1).items():
            source = checkpoint.sources(prefix + name, checkpoint.config)
            assert source.read(checkpoint.reader).tolist() == values
        bank = checkpoint.sources(prefix + "ngram_embedding.weight", checkpoint.config)
        assert len(bank.keys) == 128
        first, second = (checkpoint.reader.tensor(key) for key in bank.keys[:2])
        sample = torch.empty(12, dtype=first.dtype)
        bank.copy_into(checkpoint.reader, first.numel() - 5, sample)
        torch.testing.assert_close(
            sample, torch.cat((first.flatten()[-5:], second.flatten()[:7]))
        )


def test_reference_logits_gradients_and_adamw(tmp_path):
    transformers = pytest.importorskip("transformers.models.qwen4_moe")
    torch.manual_seed(4721)
    item = entry("qwen4moe-tiny")
    config = item.config()
    metadata = to_huggingface(config)
    hf = transformers.Qwen4MoeTextConfig(**metadata)
    hf._attn_implementation = "eager"
    hf.use_kernelized_func = False
    hf.use_cache = False
    reference = transformers.Qwen4MoeForCausalLM(hf).float().train()
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    save_file(reference.state_dict(), tmp_path / "model.safetensors")
    model = item.model_class("mlops")(config).train()
    name = next(iter(model.mapped_parameters))
    assert not model.get_parameter(name).requires_grad
    model.get_parameter(name).requires_grad_(True)
    tokens = torch.tensor([[7, 9, 3, 7, 9, 2, 7, 9, 3, 7, 9, 3, 7, 9, 3]])
    labels = tokens.roll(-1, -1).flatten()
    with reader(item.family)(tmp_path) as checkpoint:
        assert not checkpoint.load_into(model)["unused"]
        result = model(tokens)
        expected = reference(input_ids=tokens).logits
        torch.testing.assert_close(result, expected, atol=2e-5, rtol=1e-4)
        for logits in (result, expected):
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels).backward()

        class ReferenceWeights:
            def __init__(self, gradients):
                self.gradients = gradients

            def tensor(self, key):
                value = reference.get_parameter(key)
                return value.grad if self.gradients else value

        for gradients in (True, False):
            if not gradients:
                for network in (model, reference):
                    torch.optim.AdamW(
                        network.parameters(), lr=0.001, eps=1e-6, foreach=False
                    ).step()
            for name, parameter in model.named_parameters():
                source = checkpoint.sources(name, config)
                actual = parameter.grad if gradients else parameter
                if actual is None:
                    assert all(
                        reference.get_parameter(key).grad is None for key in source.keys
                    )
                else:
                    torch.testing.assert_close(
                        actual,
                        source.read(ReferenceWeights(gradients)),
                        atol=1e-5,
                        rtol=1e-4,
                        msg=name,
                    )


@pytest.mark.parametrize("seed", [11, 99])
def test_sparse_attention_and_ngrams_reset_at_packed_boundaries(seed):
    torch.manual_seed(seed)
    item = entry("qwen4moe-tiny")
    model = item.model_class("mlops")(item.config()).eval()
    tokens = torch.tensor([[2, 3, 4, 5, 6, 1, 3, 7, 8, 1, 2, 2, 5, 1, 6]])
    with torch.no_grad():
        packed = model(tokens, [5, 10])
        independent = torch.cat((model(tokens[:, :5]), model(tokens[:, 5:])), dim=1)
    torch.testing.assert_close(packed, independent, atol=3e-6, rtol=1e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA sparse attention"
)
@pytest.mark.parametrize("policy", ["cost-input", "cost-attention", "attention-input"])
@pytest.mark.parametrize("variant,budget", [("save", 1), ("recompute", 0)])
def test_sparse_variants_use_forward_choices_and_saved_normalizers(
    policy, variant, budget
):
    import mlops
    from torch.fx.experimental.proxy_tensor import make_fx

    from localmotion.pytorch.capture.aot import capture_graph_pair
    from localmotion_workloads.policies.text import retention

    torch.manual_seed(911)
    tokens = 31
    q, k, v = [
        torch.randn(
            1,
            tokens,
            heads,
            32,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for heads in (8, 2, 2)
    ]
    pos = torch.arange(tokens, device="cuda")[None]
    end = pos[:, 3::4].contiguous()

    def apply(q, k, v, end, pos):
        starts = mlops.select_compressed_blocks(
            q.detach(), k.detach()[:, 3::4, 0], end, pos, 4, 12
        )
        return mlops.selected_block_attention(q, k, v, starts, 4).sigmoid()

    inputs = (q, k, v, end, pos)
    expected = apply(*inputs)
    tangent = torch.randn_like(expected)
    gradients = torch.autograd.grad(expected, (q, k, v), tangent)
    pair = capture_graph_pair(
        make_fx(apply)(*inputs),
        inputs,
        original_output=expected,
        memory_budget=budget,
        retention=retention(policy, chunked=False).variant(variant),
    )
    fwd, bwd = pair.forward.graph_module, pair.backward.graph_module
    assert (
        "mlops.select_compressed_blocks.default" not in pair.backward.operator_targets
    )
    if variant == "recompute" or policy == "attention-input":
        replayed = (
            "mlops.selected_block_gqa_fwd.default" in pair.backward.operator_targets
        )
        assert replayed == (variant == "recompute" and policy != "cost-attention")
    with torch.no_grad():
        result = fwd(*inputs)
        saved = result[-pair.saved_value_count :]
        assert any(
            tuple(x.shape) == (1, tokens, 4) and x.dtype == torch.int32 for x in saved
        )
        assert any(
            tuple(x.shape) == (1, tokens, 8) and x.dtype == torch.float32 for x in saved
        )
        actual = bwd(*saved, tangent)
    torch.testing.assert_close(result[0], expected)
    for want, got in zip(gradients, actual[:3], strict=True):
        torch.testing.assert_close(got, want, rtol=0.016, atol=0.008)


@pytest.mark.parametrize("preset", ["tiny", "35b-a3b"])
def test_cpu_row_hint_matches_packed_embedding_with_eos(preset):
    import numpy as np

    from localmotion_workloads.inputs.text.preparation import (
        BOUNDARIES,
        LENGTHS,
        TOKENS,
    )
    from localmotion_workloads.models.families.qwen.qwen4moe.config import PRESETS
    from localmotion_workloads.models.families.qwen.qwen4moe.training import _row_ids

    c = PRESETS[preset]
    tokens = np.array([[13, 17, c.eos_token_id, 28, 9, 12, 23, 11]], dtype=np.int64)
    lengths = np.array([5, 3, 0], dtype=np.int32)
    layer = c.ple_layer_ids[0] - 1
    ids = _row_ids(c, layer, {TOKENS: tokens, LENGTHS: lengths})
    # Compute each sequence's n-grams independently, including EOS padding.
    buffers = constants(c, layer)
    expected = []
    for doc in (tokens[0, :5].tolist(), tokens[0, 5:].tolist()):
        for i, token in enumerate(doc):
            mixed = token * buffers["layer_multipliers"][0]
            history = True
            for lag in range(1, c.ngram_size):
                history = history and i >= lag and doc[i - lag] != c.eos_token_id
                prev = doc[i - lag] if history else c.eos_token_id
                mixed ^= prev * buffers["layer_multipliers"][lag]
                for h in range(c.heads_per_ngram):
                    j = (lag - 1) * c.heads_per_ngram + h
                    expected.append(
                        mixed % buffers["ngram_heads_vocab_sizes"][j]
                        + buffers["ngram_heads_offsets"][j]
                    )
    np.testing.assert_array_equal(ids, expected)

    # The SSD row hint must use the same cross-rank n-gram input as the PLE.
    # Shards include both an EOS reset and a packed document boundary.
    width = c.ngram_size - 1
    padded = np.pad(tokens, ((0, 0), (width, 0)))
    parts = [
        _row_ids(
            c,
            layer,
            {
                TOKENS: tokens[:, start : start + 2],
                LENGTHS: lengths,
                BOUNDARIES: np.arange(0, 9, 2, dtype=np.int32) - start,
                ("inputs", "context_history"): padded[:, start : start + width],
            },
        )
        for start in range(0, 8, 2)
    ]
    np.testing.assert_array_equal(np.concatenate(parts), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shards", [1, 4])
def test_exact_ssd_rows_match_device_hashes_on_packed_inputs(shards):
    import mlops
    import numpy as np

    from localmotion_workloads.inputs.text.preparation import (
        BOUNDARIES,
        LENGTHS,
        TOKENS,
    )
    from localmotion_workloads.models.families.qwen.qwen4moe.config import PRESETS
    from localmotion_workloads.models.families.qwen.qwen4moe.training import _row_ids

    c = PRESETS["35b-a3b"]
    layer = c.ple_layer_ids[0] - 1
    meta = constants(c, layer)
    # Include a split inside a document, EOS next to a split and an empty slot.
    lengths = np.array([129, 63, 64, 0], dtype=np.int32)
    tokens = np.random.default_rng(8).integers(
        0, c.vocab_size, size=(1, 256), dtype=np.int64
    )
    tokens[0, [35, 63, 131]] = c.eos_token_id
    pos = np.concatenate([np.arange(n) for n in lengths]).reshape(tokens.shape)
    expected = mlops.qwen4.ngram_indices(
        torch.tensor(tokens, device="cuda"),
        torch.tensor(pos, device="cuda"),
        *(
            torch.tensor(meta[k], device="cuda")
            for k in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            )
        ),
        c.eos_token_id,
    )
    width = c.ngram_size - 1
    padded = np.pad(tokens, ((0, 0), (width, 0)))
    bounds = np.arange(shards + 1, dtype=np.int32) * (tokens.size // shards)
    actual = []
    for start, end in itertools.pairwise(bounds):
        fields = {TOKENS: tokens[:, start:end], LENGTHS: lengths}
        if shards > 1:
            fields[BOUNDARIES] = bounds - start
            fields["inputs", "context_history"] = padded[:, start : start + width]
        actual.append(_row_ids(c, layer, fields))
    np.testing.assert_array_equal(
        np.concatenate(actual), expected.cpu().numpy().reshape(-1)
    )
