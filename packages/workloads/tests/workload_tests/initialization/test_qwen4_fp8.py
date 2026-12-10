"""Quantized Qwen MoE storage, bounded checkpoint conversion and precision selection."""

import json
import os
from math import prod
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from localmotion import parameter_summary
from localmotion.execution.tensors import TensorChunk
from localmotion_client import LoRA, Model, Objective, TrainingSetup
from localmotion_workloads.initialization.decoder import FromCheckpoint
from localmotion_workloads.models.catalog import entry, reader
from localmotion_workloads.models.families.qwen.qwen4moe import config as qwen4
from localmotion_workloads.models.families.qwen.qwen35moe import config as qwen35


@pytest.mark.parametrize(
    "family,module,root,scale_dtype",
    [
        ("qwen35moe", qwen35, "model.", torch.bfloat16),
        ("qwen4moe", qwen4, "model.language_model.", torch.float32),
    ],
)
def test_packed_master_and_encoded_components_read_the_same_checkpoint(
    tmp_path, monkeypatch, family, module, root, scale_dtype
):
    config = entry(f"{family}-tiny").config()
    metadata = module.to_huggingface(config)
    metadata["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic",
    }
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    weights = {root + "embed_tokens.weight": torch.empty((1, 1), dtype=torch.bfloat16)}
    for expert in range(config.n_experts):
        for index, field in enumerate(("gate_proj", "up_proj")):
            key = f"{root}layers.1.mlp.experts.{expert}.{field}."
            value = 2 * expert + index + 1
            weights[key + "weight"] = torch.full((128, 128), float(value)).to(
                torch.float8_e4m3fn
            )
            weights[key + "weight_scale_inv"] = torch.tensor(
                [[value * 0.25]], dtype=scale_dtype
            )
    save_file(weights, tmp_path / "model.safetensors")
    bank = "blocks.1.moe.experts.gate_up_weight"
    shape = (config.n_experts, 256, 128)
    # The last row of expert 0's up projection precedes expert 1's gate.
    offset = 256 * 128 - 1
    with FromCheckpoint(family, tmp_path) as loader:
        released = []
        source = loader.checkpoint.reader
        release_pages = source.release_pages

        def record(key):
            released.append(key)
            release_pages(key)

        monkeypatch.setattr(source, "release_pages", record)
        for suffix, prefix, dtype, expected in (
            ("._data", "", torch.float8_e4m3fn, [2, 3]),
            ("", "master.", torch.float32, [1, 2.25]),
        ):
            out = torch.empty(2, dtype=dtype)
            loader(
                TensorChunk(prefix + bank + suffix, shape, dtype, offset, prod(shape)),
                out,
            )
            torch.testing.assert_close(out.float(), torch.tensor(expected).float())
        touched = {
            f"{root}layers.1.mlp.experts.{field}"
            for field in ("0.up_proj", "1.gate_proj")
        }
        assert set(released) == {
            f"{p}.{s}" for p in touched for s in ("weight", "weight_scale_inv")
        }
        out = torch.empty(2)
        request = TensorChunk(
            bank + "._scale",
            (config.n_experts, 2, 1),
            out.dtype,
            1,
            2 * config.n_experts,
        )
        loader(request, out)
        torch.testing.assert_close(out, torch.tensor([0.5, 0.75]))
        spans = loader.checkpoint_ranges(request, out.numel())
        if scale_dtype == torch.float32:
            assert sum(span.nbytes for span in spans) == out.nbytes
        else:
            assert spans is None


@pytest.fixture(scope="module")
def directory():
    root = Path(
        os.environ.get(
            "QWEN_CHECKPOINT", Path.home() / "training/models/Qwen4-35B-A3B-FP8"
        )
    )
    if not (root / "model.safetensors.index.json").exists():
        pytest.skip("requires the Qwen4-35B-A3B-FP8 checkpoint")
    return root


def test_checkpoint_slices_cross_projection_and_engram_shard_boundaries(directory):
    with reader("qwen4moe")(directory) as checkpoint:
        assert checkpoint.config.fp8_checkpoint
        name = "blocks.38.moe.experts.gate_up_weight"
        shape = (256, 1024, 2048)
        root = "model.language_model.layers.38.mlp.experts.0."
        offset = 512 * 2048 - 9
        for dtype, field in ((torch.float8_e4m3fn, "._data"), (torch.float32, "")):
            actual = torch.empty(23, dtype=dtype)
            checkpoint.copy_chunk(name + field, shape, offset, actual)
            expected = []
            for proj, row, cols in (
                ("gate_proj", 511, slice(-9, None)),
                ("up_proj", 0, slice(14)),
            ):
                key = root + proj
                raw = checkpoint.reader.tensor(key + ".weight")[row, cols].float()
                idx = -1 if row else 0
                scale = checkpoint.reader.tensor(key + ".weight_scale_inv")[
                    row // 128, idx
                ]
                expected.append(raw if field else raw * scale)
            assert torch.equal(actual.float(), torch.cat(expected))
        actual = torch.empty(10)
        checkpoint.copy_chunk(name + "._scale", (256, 8, 16), 4 * 16 - 3, actual)
        expected = torch.cat(
            (
                checkpoint.reader.tensor(root + "gate_proj.weight_scale_inv").flatten()[
                    -3:
                ],
                checkpoint.reader.tensor(root + "up_proj.weight_scale_inv").flatten()[
                    :7
                ],
            )
        )
        assert torch.equal(actual, expected)
        name = "blocks.1.ple.ple_embedding.ngram_embedding.weight"
        source = checkpoint.sources(name, checkpoint.config)
        keys = source.keys
        assert len(keys) == 128
        first, second = [checkpoint.reader.tensor(k) for k in keys[:2]]
        raw = torch.cat((first.flatten()[-5:].float(), second.flatten()[:13].float()))
        scale = checkpoint.reader.tensor(
            keys[0].rsplit("shard_", 1)[0] + "weight_scale"
        )
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            actual = torch.empty(18, dtype=dtype)
            checkpoint.copy_chunk(name, (160003584, 128), first.numel() - 5, actual)
            expected = raw if dtype == torch.float8_e4m3fn else (raw * scale).bfloat16()
            assert torch.equal(actual.float(), expected.float())


def test_fp32_master_loads_dequantized_slice_from_logical_bank(directory):
    name = "blocks.39.moe.experts.down_weight"
    shape = (256, 2048, 512)
    request = TensorChunk("master." + name, shape, torch.float32, 126, prod(shape))
    destination = torch.empty(5)
    with FromCheckpoint("qwen4moe", directory) as loader:
        assert loader.checkpoint_ranges(request, destination.numel()) is None
        loader(request, destination)
        raw = "model.language_model.layers.39.mlp.experts.0.down_proj."
        data = loader.checkpoint.reader.tensor(raw + "weight")[0, 126:131].float()
        scales = loader.checkpoint.reader.tensor(raw + "weight_scale_inv")[0]
        torch.testing.assert_close(
            destination, data * scales[torch.arange(126, 131) // 128]
        )


@pytest.mark.parametrize("mode", ["lora", "last", "checkpoint"])
def test_trainable_bank_precision_and_logical_names(directory, mode):
    name = "blocks.39.moe.experts.gate_up_weight"
    model = Model.from_pretrained(
        str(directory),
        trainable=(name,) if mode != "lora" else None,
        lora=LoRA(rank=32, alpha=32) if mode == "lora" else None,
        config={"trainable_compute_weights": "checkpoint"}
        if mode == "checkpoint"
        else {},
    )
    summary = parameter_summary(
        TrainingSetup(model=model, objective=Objective("cross_entropy"))
    )
    bank = {r.name: r for r in summary.parameters}
    assert bank[name].trainable == (mode != "lora")
    assert bank[name].storage_dtypes == (
        () if mode == "last" else ("float8_e4m3fn", "float32")
    )
    assert bank["blocks.39.moe.experts.down_weight"].storage_dtypes == (
        "float8_e4m3fn",
        "float32",
    )
    assert (
        bank["blocks.1.ple.ple_embedding.ngram_embedding.weight"].dtype
        == "float8_e4m3fn"
    )
    assert not any(r.trainable for r in summary.parameters if ".indexer." in r.name)
