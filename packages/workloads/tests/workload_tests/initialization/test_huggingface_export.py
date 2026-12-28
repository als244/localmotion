"""CPU interchange, including inverse transforms and merged adapter semantics."""

import json
from dataclasses import replace

import pytest
import torch

from localmotion.training.components.packages import load_registry
from localmotion_client import LoRA, Model, Weights
from localmotion_client._records import plain
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.frozen import FrozenBase
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_workloads.components.decoder.configuration import create
from localmotion_workloads.initialization import huggingface
from localmotion_workloads.initialization.huggingface import export_decoder
from localmotion_workloads.models.catalog import reader


def decoder(name, *, lora=False, tied=False):
    fields = {}
    if name in ("qwen35", "qwen35moe"):
        fields["zero_centered_norm"] = True
    if tied:
        fields["tied_embeddings"] = True
    resolved = load_registry(["localmotion-workloads"]).resolve_model(
        name,
        settings=Model(
            name,
            config={"preset": "tiny", "architecture": fields},
            lora=LoRA(4, alpha=8) if lora else None,
            precision={"compute_dtype": "float32", "lora_dtype": "float32"},
        ),
        logical=True,
    )
    settings = resolved.component.config(**plain(resolved.config))
    model = create(settings)
    weights = dict(model.named_parameters()) | {
        k: v
        for k, v in model.named_buffers()
        if k.split(".")[-1] in reader(name).checkpoint_buffers
    }
    return settings, model, weights


def frozen_base(artifact=None):
    source = ComponentSource("fixture", "1", "a" * 64)
    initial = (
        Weights.artifact(artifact.id)
        if artifact is not None
        else Weights.pretrained("/original", revision="pinned")
    )
    return FrozenBase(Model("qwen3", initialize=initial), source, artifact)


@pytest.mark.parametrize("change", [{"alpha": 3.0}, {"rank": 2}, {}])
def test_adapter_export_requires_uniform_scaling(tmp_path, monkeypatch, change):
    settings, model, weights = decoder("qwen3", lora=True)
    adapters = {k: v for k, v in weights.items() if k.endswith(("lora_a", "lora_b"))}
    first = next(m for m in model.modules() if hasattr(m, "lora_config"))
    first.lora_config = replace(first.lora_config, **change)
    monkeypatch.setattr(huggingface, "create", lambda _: model)
    args = (settings, adapters, tmp_path, None, 8 << 20, frozen_base())
    if change:
        with pytest.raises(ValueError, match=r"merged export.*rank or alpha"):
            export_decoder(*args, merge_lora=False)
        assert not list(tmp_path.iterdir())
    else:
        export_decoder(*args, merge_lora=False)
        config = json.loads((tmp_path / "adapter_config.json").read_text())
        assert (config["r"], config["lora_alpha"]) == (4, 8)


def test_frozen_base_errors_distinguish_artifacts_from_missing_directory(tmp_path):
    settings, _, weights = decoder("qwen3")
    output = tmp_path / "output"
    frozen = frozen_base(ArtifactRef("base", "b" * 64, 64))
    for base in (None, tmp_path):
        with pytest.raises(ValueError, match=r"frozen base.*LocalMotion artifact"):
            export_decoder(settings, weights, output, base, 8 << 20, frozen)
    with pytest.raises(ValueError, match="original Hugging Face directory"):
        export_decoder(settings, weights, output, None, 8 << 20, frozen_base())


@pytest.mark.parametrize(
    "name", ["qwen3", "qwen35", "qwen3moe", "qwen35moe", "qwen4moe", "olmoe", "llama3"]
)
def test_decoder_round_trip(tmp_path, name):
    settings, _, weights = decoder(name)
    export_decoder(settings, weights, tmp_path, None, 256 << 10, None)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == sum(v.nbytes for v in weights.values())
    with reader(name)(tmp_path) as checkpoint:
        for key, weight in weights.items():
            actual = checkpoint.sources(key, checkpoint.config).read(checkpoint.reader)
            torch.testing.assert_close(actual, weight, atol=0, rtol=0)


def test_tied_embeddings_and_single_shard(tmp_path):
    settings, _, weights = decoder("qwen3", tied=True)
    weights["lm_head.weight"] = weights["embed.weight"]
    export_decoder(settings, weights, tmp_path, None, 10 << 20, None)
    weights["lm_head.weight"] = weights["embed.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        export_decoder(settings, weights, tmp_path, None, 10 << 20, None)
    assert (tmp_path / "model.safetensors").is_file()
    with reader("qwen3")(tmp_path) as checkpoint:
        assert checkpoint.config.tied_embeddings
        assert "lm_head.weight" not in checkpoint.reader.info
        assert "model.embed_tokens.weight" in checkpoint.reader.info


@torch.no_grad()
def test_merged_shared_outer_and_split_projections(tmp_path):
    settings, model, weights = decoder("qwen35moe", lora=True)
    for name, param in weights.items():
        if name.endswith(("lora_b", "lora_gate_up_b", "lora_down_b")):
            param.normal_()
    export_decoder(settings, weights, tmp_path, None, 8 << 20, None)
    with reader("qwen35moe")(tmp_path) as checkpoint:

        def tensor(name):
            return checkpoint.sources(name, checkpoint.config).read(checkpoint.reader)

        prefix = "blocks.0.moe.experts."
        a1, a3 = weights[prefix + "lora_gate_up_a"].chunk(2, dim=1)
        b1, b3 = weights[prefix + "lora_gate_up_b"].chunk(2, dim=1)
        for leaf, delta in (
            ("gate_up", torch.cat([b1 @ a1, b3 @ a3], dim=1)),
            ("down", weights[prefix + "lora_down_b"] @ weights[prefix + "lora_down_a"]),
        ):
            key = prefix + leaf + "_weight"
            torch.testing.assert_close(tensor(key), weights[key] + 2 * delta)
        key = "blocks.0.mixer.w_qkvz"
        hidden = torch.randn(12, model.config.d_model)
        torch.testing.assert_close(
            hidden @ tensor(key + ".weight").T,
            model.get_submodule(key)(hidden),
            atol=1e-5,
            rtol=1e-5,
        )
    with pytest.raises(ValueError, match="mismatch"):
        export_decoder(
            settings,
            {k: v for k, v in weights.items() if not k.endswith("lora_a")},
            tmp_path,
            None,
            8 << 20,
            None,
        )


def test_base_special_token_ids_and_generation_settings(tmp_path):
    settings, model, weights = decoder("qwen3")
    base, output = tmp_path / "base", tmp_path / "model"
    base.mkdir()
    output.mkdir()
    data = {
        "text_config": {
            "vocab_size": model.config.vocab_size,
            "eos_token_id": [12, 13],
        },
        "pad_token_id": 14,
        "bos_token_id": 10,
        "vision_config": {"hidden_size": 56},
    }
    (base / "config.json").write_text(json.dumps(data))
    (base / "generation_config.json").write_text('{"eos_token_id": [12, 13]}')
    (base / "tokenizer_config.json").write_text('{"add_bos_token": true}')
    export_decoder(settings, weights, output, base, 8 << 20, None)
    info = json.loads((output / "config.json").read_text())
    assert info["eos_token_id"] == [12, 13]
    assert info["bos_token_id"] == 10 and info["pad_token_id"] == 14
    assert "vision_config" not in info
    for name in ("tokenizer_config.json", "generation_config.json"):
        assert (output / name).read_bytes() == (base / name).read_bytes()
    (base / "config.json").write_text('{"vocab_size": 3}')
    with pytest.raises(ValueError, match="vocabulary"):
        export_decoder(settings, weights, output, base, 8 << 20, None)
