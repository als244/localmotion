"""Offline recovery of omitted pretrained tensors from their recorded source."""

from dataclasses import asdict

import huggingface_hub.constants
import pytest
import torch

from localmotion_client import Model, Weights
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.frozen import FrozenBase
from localmotion_workloads.initialization import local_files
from localmotion_workloads.initialization.huggingface import export_decoder
from localmotion_workloads.models.catalog import reader
from workload_tests.initialization.test_huggingface_export import decoder


def pinned_base(directory, family, *, hub=False):
    reference, _, files = local_files.describe(str(directory), verify_checksums=True)
    revision = local_files.revision(files)
    if hub:
        reference, revision = "research/model", "b" * 40
    weights = Weights(
        "pretrained",
        reference=reference,
        revision=revision,
        metadata={"files": [asdict(file) for file in files]},
    )
    return FrozenBase(
        Model(family, initialize=weights), ComponentSource("fixture", "1", "a" * 64)
    )


@pytest.mark.parametrize("hub", [False, True])
def test_omitted_weights_use_original_source_offline(tmp_path, monkeypatch, hub):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    if not hub:
        base = tmp_path / "base"
    else:
        base = tmp_path / "models--research--model" / "snapshots" / ("b" * 40)
    base.mkdir(parents=True)
    settings, _, all_weights = decoder("qwen3")
    export_decoder(settings, all_weights, base, None, 256 << 10, None)
    (base / "tokenizer.json").write_text("{}")
    frozen = pinned_base(base, "qwen3", hub=hub)
    if hub:
        # Real snapshots link into a separate blob store.
        blob = tmp_path / "blob"
        (base / "config.json").rename(blob)
        (base / "config.json").symlink_to(blob)
    output = tmp_path / "result"
    output.mkdir()
    key = "embed.weight"
    updates = {key: torch.zeros_like(all_weights[key])}
    export_decoder(settings, updates, output, None, 256 << 10, frozen)
    assert (output / "tokenizer.json").read_text() == "{}"
    with reader("qwen3")(output) as checkpoint:
        for name, value in all_weights.items():
            actual = checkpoint.sources(name, checkpoint.config).read(checkpoint.reader)
            torch.testing.assert_close(actual, updates.get(name, value), atol=0, rtol=0)

    # No guessing other revisions or downloading missing files.
    moved = tmp_path / "elsewhere"
    base.rename(moved)
    with pytest.raises(ValueError, match="base_checkpoint"):
        export_decoder(settings, updates, output, None, 256 << 10, frozen)
    export_decoder(settings, updates, output, moved, 256 << 10, frozen)
    base.mkdir()
    (base / "config.json").write_bytes((moved / "config.json").read_bytes())
    with pytest.raises(ValueError, match=r"missing .*base_checkpoint"):
        export_decoder(settings, updates, output, None, 256 << 10, frozen)
    export_decoder(settings, updates, output, moved, 256 << 10, frozen)
    (moved / "config.json").write_bytes((moved / "config.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="size differs"):
        export_decoder(settings, updates, output, moved, 256 << 10, frozen)


def test_no_lookup_for_unpinned_revision(monkeypatch, tmp_path):
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda *a, **k: pytest.fail("cache lookup"),
    )
    settings, _, weights = decoder("qwen3")
    frozen = FrozenBase(
        Model(
            "qwen3", initialize=Weights.pretrained("research/model", revision="main")
        ),
        ComponentSource("fixture", "1", "a" * 64),
    )
    with pytest.raises(ValueError, match="base_checkpoint"):
        export_decoder(settings, weights, tmp_path, None, 256 << 10, frozen)
