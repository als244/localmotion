"""Family metadata stays lightweight and pins affected training components."""

import subprocess
import sys
from dataclasses import replace

import pytest

from localmotion.training.components import load_registry
from localmotion_workloads.components import source
from localmotion_workloads.models import families


def test_catalog_and_family_metadata_load_without_framework_or_engine():
    script = """
import builtins, sys, json
from dataclasses import asdict
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'triton', 'mlops', 'localmotion'):
        raise AssertionError('metadata imported runtime code: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from localmotion_workloads.models import catalog
from localmotion_workloads.models.families import families, checkpoint_families
assert catalog.names() and checkpoint_families()
assert all(family.name for family in families())
for name in catalog.names():
    config = catalog.entry(name).config()
    restored = type(config)(**json.loads(json.dumps(asdict(config))))
    assert config == restored, name
assert not any('.implementations.' in name for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.parametrize(
    "family",
    ["llama3", "qwen3", "qwen35", "olmoe", "qwen3moe", "qwen35moe", "regression"],
)
def test_family_registration_changes_invalidate_saved_model_source(monkeypatch, family):
    original = load_registry(["localmotion-workloads"])
    resolved = original.resolve_model(family)
    other = original.resolve_model("qwen3" if family != "qwen3" else "llama3")
    add = source._add

    def changed(digest, name, path):
        add(digest, name, path)
        if name == f"{families.source_directory(family)}/registration.py":
            digest.update(b"changed family declaration")

    monkeypatch.setattr(source, "_add", changed)
    current = load_registry(["localmotion-workloads"])
    with pytest.raises(ValueError, match="source changed"):
        current.resolve_model(family, source=resolved.source)
    assert current.resolve_model(other.component.id).source == other.source
    _, old_source = original.model_reference("localmotion/huggingface@1")
    with pytest.raises(ValueError, match="source changed"):
        current.model_reference("localmotion/huggingface@1", source=old_source)


def test_duplicate_pretrained_identifiers_fail_instead_of_selecting_a_family(
    monkeypatch,
):
    first, second = families.families()[:2]
    monkeypatch.setattr(
        families,
        "families",
        lambda: (first, replace(second, checkpoint_types=first.checkpoint_types)),
    )
    with pytest.raises(ValueError, match="registered twice"):
        families.checkpoint_families()


@pytest.mark.parametrize(
    "metadata, family",
    [
        ({"model_type": "glm_moe_dsa"}, "glm53"),
        ({"model_type": "glm5_next_text"}, "glm53_flash"),
        (
            {
                "model_type": "glm5_next",
                "text_config": {"model_type": "glm5_next_text"},
            },
            "glm53_flash",
        ),
    ],
)
def test_glm_checkpoint_identification_uses_the_family_declaration(metadata, family):
    from localmotion_workloads.models.catalog.sources import checkpoint_family

    assert checkpoint_family(metadata) == family


def test_documented_family_paths_preserve_class_identity():
    from importlib import import_module

    for item in families.families():
        if not item.presets:
            continue
        old = f"localmotion_workloads.models.{item.name}"
        assert (
            import_module(old + ".config").Config
            is families.family_module(item.name, "config").Config
        )
        for implementation in item.implementations:
            module = import_module(f"{old}.implementations.{implementation}")
            assert module.Model is item.model_class(implementation)


def test_changing_glm_flash_layers_only_invalidates_the_flash_family(monkeypatch):
    original = load_registry(["localmotion-workloads"])
    add = source._add

    def changed(digest, name, path):
        add(digest, name, path)
        if name.endswith("/glm53_flash/model/layers.py"):
            digest.update(b"changed Flash hyper-connections")

    monkeypatch.setattr(source, "_add", changed)
    current = load_registry(["localmotion-workloads"])
    for name in families.BUILTINS:
        before = original.resolve_model(name).source
        after = current.resolve_model(name).source
        assert (before != after) == (name == "glm53_flash"), name
