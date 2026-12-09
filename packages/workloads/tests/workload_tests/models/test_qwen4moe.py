"""Published Qwen4 text weights, packed sequences and independent training parity."""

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
