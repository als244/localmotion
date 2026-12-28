"""Inkling interchange with padded vocabulary and mixed frozen expert storage."""

import json

import pytest
import torch

from localmotion.training.components.packages import load_registry
from localmotion_client import LoRA, Model
from localmotion_client._records import plain
from localmotion_workloads.components.pretrained import resolve_local
from localmotion_workloads.initialization.huggingface import export_decoder
from localmotion_workloads.models.catalog import reader
from workload_tests.initialization.test_checkpoints import (
    huggingface_state,
    write_inkling_mixed,
)
from workload_tests.initialization.test_export_base import pinned_base
from workload_tests.initialization.test_huggingface_export import decoder

FAMILY = "inkling2_mini"


def test_inkling_dense_export(tmp_path):
    settings, model, weights = decoder(FAMILY)
    expected = huggingface_state(FAMILY, model, model.config)
    export_decoder(settings, weights, tmp_path, None, 64 << 10, None)
    restored = resolve_local(Model.from_pretrained(str(tmp_path)))
    assert restored.name == "localmotion/inkling2_mini@1"
    with reader(FAMILY)(tmp_path) as checkpoint:
        assert set(checkpoint.keys()) == set(expected)
        for name, value in expected.items():
            assert torch.equal(checkpoint.reader.tensor(name), value), name
        assert checkpoint.config.vocab_size == model.config.vocab_size
        assert (
            checkpoint.config.embedding_vocab_size == model.config.embedding_vocab_size
        )
        assert checkpoint.config.core_end == model.config.core_end


@pytest.mark.parametrize("omit", [True, False])
@torch.no_grad()
def test_inkling_mixed_lora_export(tmp_path, omit):
    base = tmp_path / "base"
    base.mkdir()
    write_inkling_mixed(base)
    path = base / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {"quant_method": "inkling2"}
    path.write_text(json.dumps(config))
    request = resolve_local(Model.from_pretrained(str(base), lora=LoRA(4, alpha=8)))
    resolved = load_registry(["localmotion-workloads"]).resolve_model(
        request.name, settings=request, logical=True
    )
    settings = resolved.component.config(**plain(resolved.config))
    from localmotion_workloads.models.catalog import build_from_checkpoint

    packed = build_from_checkpoint(
        FAMILY, base, device="cpu", dtype="bfloat16", lora={"rank": 4, "alpha": 8}
    )
    with reader(FAMILY)(base) as checkpoint:
        checkpoint.load_into(packed)
    weights = dict(packed.named_parameters())
    for key, value in weights.items():
        if "lora_" in key:
            value.normal_(std=0.25)
    output = tmp_path / "result"
    output.mkdir()
    export_decoder(
        settings,
        {k: v for k, v in weights.items() if not omit or "lora_" in k},
        output,
        None,
        64 << 10,
        pinned_base(base, FAMILY) if omit else None,
    )
    assert not (output / "hf_quant_config.json").exists()
    assert "quantization_config" not in json.loads((output / "config.json").read_text())
    restored = resolve_local(Model.from_pretrained(str(output)))
    assert set(restored.config["architecture"]["expert_formats"]) == {"dense"}
    with reader(FAMILY)(output) as checkpoint:
        for i, layer in enumerate(packed.layers):
            module = layer.mlp
            a, b = module.lora_gate_up_a.float(), module.lora_gate_up_b.float()
            gate = torch.cat(
                [y @ x for x, y in zip(a.chunk(2, 1), b.chunk(2, 1), strict=True)], 1
            )
            down = module.lora_down_b.float() @ module.lora_down_a.float()
            for bank, delta in (("w13", gate), ("w2", down)):
                key = f"model.llm.layers.{i}.mlp.experts.{bank}_weight"
                expected = ((3 if i < 2 else 4) + 2 * delta).bfloat16()
                torch.testing.assert_close(
                    checkpoint.reader.tensor(key), expected, rtol=0, atol=0
                )
