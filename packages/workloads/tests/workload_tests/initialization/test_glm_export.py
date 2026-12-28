"""GLM decoder export, checked by reloading both native layouts on CPU."""

import json

import pytest
import torch
from mlops.kernels.block_fp8 import quantize_blocks
from safetensors.torch import load_file, save_file

from localmotion.training.components.packages import load_registry
from localmotion_client import LoRA, Model
from localmotion_client._records import plain
from localmotion_workloads.components.pretrained import resolve_local
from localmotion_workloads.initialization.huggingface import export_decoder
from localmotion_workloads.models.families import family_module
from localmotion_workloads.models.families.glm.checkpoint import physical_state
from localmotion_workloads.models.families.glm.training.configuration import create
from workload_tests.initialization.test_export_base import pinned_base
from workload_tests.initialization.test_glm53_checkpoint import _materialized, _write

FAMILIES = ("glm53", "glm53_flash")


def settings_for(request):
    resolved = load_registry(["localmotion-workloads"]).resolve_model(
        request.name, settings=request, logical=True
    )
    return resolved.component.config(**plain(resolved.config))


def reload_export(output, name):
    restored = resolve_local(Model.from_pretrained(str(output)))
    assert restored.name == f"localmotion/{name}@1"
    assert restored.config["architecture"]["expert_storage"] == "bf16"
    with family_module(name, "checkpoint").GLMCheckpoint(output) as source:
        model = _materialized(source.build_model())
        source.load_into(model)
    return model


@pytest.mark.parametrize("name", FAMILIES)
@torch.no_grad()
def test_glm_round_trip(tmp_path, name):
    settings = settings_for(
        Model(name, config={"preset": "tiny", "architecture": {"max_seq_len": 4096}})
    )
    model = create(settings)
    state = physical_state(model)
    # Real GLM checkpoints carry nonconstant router correction biases.
    for key, value in state.items():
        if key.endswith("e_score_correction_bias"):
            value.normal_()
    # The public weights API defaults to masters. Exercise a master with more
    # precision than the BF16 bank supported by the checkpoint reader.
    master = "layers.1.mlp.experts.down_weight"
    saved = {**state, master: state[master].float()}
    export_decoder(settings, saved, tmp_path, None, 512 << 10, None)
    assert (tmp_path / "model.safetensors.index.json").is_file()
    restored = reload_export(tmp_path, name)
    metadata = json.loads((tmp_path / "config.json").read_text())
    assert family_module(name, "config").from_huggingface(metadata) == model.config
    actual = physical_state(restored)
    assert actual.keys() == state.keys()
    for key in state:
        torch.testing.assert_close(actual[key], state[key], rtol=0, atol=0, msg=key)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("omit", [False, True])
@torch.no_grad()
def test_glm_fp8_lora_export(tmp_path, name, omit):
    base = tmp_path / "base"
    base.mkdir()
    reader = family_module(name, "checkpoint").GLMCheckpoint
    config = family_module(name, "config").Config.tiny(hidden_size=128)
    experts, original = _write(
        base,
        fp8_experts=True,
        config=config,
        model_type=reader.model_type,
        name_for=reader.source_name,
        prefix=reader.source_prefix[:-1],
        nested=name == "glm53_flash",
    )
    path = base / "config.json"
    meta = json.loads(path.read_text())
    text = meta.get("text_config", meta)
    text["model_type"] = "glm5_next_text" if name == "glm53_flash" else "glm_moe_dsa"
    path.write_text(json.dumps(meta))
    projection = "layers.0.mlp.gate_proj"
    key = reader.source_name(projection)
    file = base / "model.safetensors"
    tensors = load_file(file)
    data, scale = quantize_blocks(tensors[key + ".weight"].float().unsqueeze(0))
    tensors[key + ".weight"] = data[0]
    tensors[key + ".weight_scale_inv"] = scale[0]
    save_file(tensors, file)
    request = resolve_local(Model.from_pretrained(str(base), lora=LoRA(4, alpha=8)))
    settings = settings_for(request)
    with reader(base) as checkpoint:
        checkpoint.build_model()
        model = create(settings)
        for key, value in physical_state(model).items():
            if "lora_" in key:
                value.normal_(std=0.25)
            elif not omit:
                checkpoint.copy_chunk(key, value.shape, 0, value.view(-1))
    weights = {
        key: value
        for key, value in physical_state(model).items()
        if not omit or "lora_" in key
    }
    output = tmp_path / "result"
    output.mkdir()
    export_decoder(
        settings,
        weights,
        output,
        None,
        1 << 20,
        pinned_base(base, name) if omit else None,
    )
    assert "quantization_config" not in json.loads((output / "config.json").read_text())
    restored = reload_export(output, name)
    layer = model.get_submodule(projection)
    expected = (data[0].float() * scale[0].float()).bfloat16().float() + 2 * (
        layer.lora_b.float() @ layer.lora_a.float()
    )
    torch.testing.assert_close(
        restored.get_submodule(projection).weight, expected.bfloat16(), rtol=0, atol=0
    )
    for i, (gate, down) in experts.items():
        module = model.layers[i].mlp.experts
        a = module.lora_gate_up_a.float().chunk(2, dim=1)
        b = module.lora_gate_up_b.float().chunk(2, dim=1)
        change = torch.cat([y @ x for x, y in zip(a, b, strict=True)], dim=1)
        actual = restored.layers[i].mlp.experts
        for value, frozen, delta in (
            (actual.gate_up_weight, gate, change),
            (
                actual.down_weight,
                down,
                module.lora_down_b.float() @ module.lora_down_a.float(),
            ),
        ):
            expected = frozen.bfloat16().float() + 2 * delta
            torch.testing.assert_close(value, expected.bfloat16(), rtol=0, atol=0)
        assert torch.equal(restored.layers[i].mlp.router, original.layers[i].mlp.router)


def test_encoded_leaves_require_declared_layouts_and_distinct_names():
    from functools import partial

    from localmotion.artifacts.state import StateId
    from localmotion.checkpoint.logical_weights import LogicalWeights
    from localmotion_workloads.initialization.huggingface import _component_name

    owner = "layers.1.mlp.experts.gate_up_weight"
    data = StateId("parameter", owner, ("_data",))
    scale = StateId("parameter", owner, ("_scale",))
    layout = {"encoding": "mlops/block-fp8@1", "axes": (0, 1, 2)}
    scales = dict(layout, blocks=(1, 128, 128))
    packed = LogicalWeights({}, ((data, layout, []), (scale, scales, [])))
    resolve = partial(_component_name, block_fp8=True)
    with pytest.raises(ValueError, match="encoded weights"):
        list(packed)
    assert set(packed.with_components(resolve)) == {owner + "._data", owner + "._scale"}
    with pytest.raises(ValueError, match="unsupported checkpoint encoding"):
        packed.with_components(partial(_component_name, block_fp8=False))
    with pytest.raises(ValueError, match="unsupported checkpoint encoding"):
        resolve(scale, dict(scales, blocks=(1, 1, 1)))
    ep = (data, dict(layout, encoding="mlops/bf16-compute@1"), [])
    assert set(LogicalWeights({}, (ep,)).with_components(resolve)) == {owner}
    with pytest.raises(ValueError, match="ambiguous"):
        LogicalWeights({owner: []}, (ep,)).with_components(resolve)
