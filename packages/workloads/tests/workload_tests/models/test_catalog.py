"""The catalog names every supplied model, and every name resolves."""

from __future__ import annotations

import pytest
import torch

from localmotion_workloads.models import catalog
from localmotion_workloads.models.families import family_module
from tools.planning.cases.full_model import spec


def test_names_are_family_then_size_and_unique() -> None:
    assert len(set(catalog.names())) == len(catalog.names())
    for item in catalog.entries():
        prefix = item.family.replace("_", "-")
        expected = prefix if item.size == "published" else f"{prefix}-{item.size}"
        assert item.name == expected, (item.name, expected)


@pytest.mark.parametrize("item", catalog.entries(), ids=lambda item: item.name)
def test_every_entry_resolves_to_its_preset_and_implementations(item) -> None:
    config_module = family_module(item.family, "config")
    assert isinstance(item.config(), config_module.Config)
    assert item.size in config_module.PRESETS
    for implementation in item.implementations:
        assert issubclass(item.model_class(implementation), torch.nn.Module)
    missing = set(catalog.IMPLEMENTATIONS) - set(item.implementations)
    for implementation in missing:
        with pytest.raises(ValueError, match="has no"):
            item.model_class(implementation)


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("llama3-3b", 3_212_749_824),
        ("llama3-70b", 70_553_706_496),
        ("llama3-405b", 405_853_388_800),
        ("qwen3-0.6b", 596_049_920),
        ("qwen3-4b", 4_022_468_096),
        ("qwen3-14b", 14_768_307_200),
        ("qwen3moe-235b-a22b", 235_093_634_560),
        ("qwen35-0.8b", 752_393_024),
        ("qwen35-4b", 4_205_751_296),
        ("qwen35moe-122b-a10b", 122_111_526_912),
        ("qwen35moe-397b-a17b", 396_346_350_336),
        ("qwen35moe-2.4t-a95b", 2_419_804_697_984),
    ],
)
def test_published_text_decoder_parameter_counts(name, count) -> None:
    """Counts from the reference text decoders with tied parameters counted once."""
    model = catalog.build_on_meta(name, dtype="bfloat16")
    assert all(parameter.is_meta for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == count


def test_the_gate_cells_keep_their_families_and_identities() -> None:
    for family in ("llama3", "qwen35", "olmoe"):
        assert f"{family}-numerical" in catalog.names()
    assert spec("llama3-8b", "mlops").identity == "mlops_llama3"
    assert spec("qwen35-9b", "pytorch").identity == "pytorch_qwen35"
    assert spec("olmoe-7b-a1b", "mlops").family == "olmoe"
    with pytest.raises(ValueError, match="has no 'pytorch'"):
        spec("qwen3moe-30b-a3b", "pytorch")
    with pytest.raises(ValueError, match="unknown model"):
        spec("llama3-8B", "mlops")


def test_configuration_changes_reach_the_entry_and_bad_fields_are_refused() -> None:
    manifest = spec("llama3-tiny", "pytorch", n_layers=1, max_seq_len=64)
    assert manifest.model_config.n_layers == 1
    assert manifest.model_config.max_seq_len == 64
    with pytest.raises(ValueError, match="llama3-tiny"):
        spec("llama3-tiny", "pytorch", layers=1)


@pytest.mark.parametrize(
    "item",
    [item for item in catalog.entries() if item.size == "tiny"],
    ids=lambda item: item.name,
)
def test_tiny_shapes_construct_on_meta_in_every_implementation(item) -> None:
    for implementation in item.implementations:
        model = catalog.build_on_meta(item.name, implementation, dtype="bfloat16")
        parameters = list(model.parameters())
        assert parameters and all(p.is_meta for p in parameters)
        # A mixer may keep its own state in FP32; the weights follow the dtype.
        embeddings = model.get_submodule(
            "embed" if hasattr(model, "embed") else "embed_tokens"
        )
        assert embeddings.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("name", ["glm53-tiny", "glm53-flash-tiny"])
@pytest.mark.parametrize("storage", ["bf16", "fp8_block"])
def test_glm_catalog_construction_uses_shared_lora_selection(name, storage):
    model = catalog.build_on_meta(
        name,
        "mlops",
        expert_storage=storage,
        lora={"rank": 4, "alpha": 8, "factor_dtype": "float32"},
    )
    trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert trained and all("lora_" in name for name in trained)
    assert "layers.1.mlp.experts.lora_gate_up_a" in trained
    assert trained["layers.1.mlp.experts.lora_gate_up_a"].shape[:2] == (1, 8)
    assert "layers.1.mlp.shared_experts.gate_proj.lora_a" in trained
    assert all(p.is_meta and p.dtype == torch.float32 for p in trained.values())
    assert not any(
        ".indexer." in name or "_b_proj." in name or name.startswith("lm_head.")
        for name in trained
    )
    assert not model.layers[1].mlp.experts.gate_up_weight.requires_grad


def test_build_on_meta_applies_lora_and_configuration_changes() -> None:
    model = catalog.build_on_meta(
        "llama3-tiny",
        "mlops",
        dtype="bfloat16",
        lora={"rank": 4, "alpha": 4, "factor_dtype": "float32"},
        max_seq_len=64,
    )
    assert model.config.max_seq_len == 64
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora" in name for name in trainable)


def test_mixtures_and_expert_parallel_follow_the_families() -> None:
    for item in catalog.entries():
        assert item.mixture == (item.family not in {"llama3", "qwen3", "qwen35"})
        assert item.expert_parallel == (
            item.family in {"olmoe", "qwen3moe", "qwen35moe", "qwen4moe"}
        )
    assert set(catalog.expert_parallel_names()) == {
        item.name for item in catalog.entries() if item.expert_parallel
    }
