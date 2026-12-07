"""Qwen input ownership and bounded initialization."""

import json
import math

import numpy as np
import pytest
import torch

from localmotion.execution.tensors import TensorChunk
from localmotion_workloads.initialization.decoder import Initialize
from localmotion_workloads.models.decoder.rotary import RotaryEmbedding
from localmotion_workloads.models.families.qwen.qwen3moe.config import PRESETS
from qualification.reference.training.data.calls import Inputs


def test_initializer_reconstructs_identical_shards_and_rotary_tables():
    config = PRESETS["tiny"]
    initialize = Initialize("qwen3moe", config, seed=41)
    initialize.block_elements = 257

    def fill(name, shape, dtype, width):
        tensor = torch.empty(math.prod(shape), dtype=dtype)
        for start in range(0, tensor.numel(), width):
            initialize(
                TensorChunk(name, shape, dtype, start, tensor.numel()),
                tensor[start : start + width],
            )
        return tensor.reshape(shape)

    rotary = RotaryEmbedding(config.rotary_width, base=config.rope_base, capacity=16)
    for name, shape, dtype in (
        ("blocks.0.moe.experts.gate_up_weight", (8, 64, 128), torch.bfloat16),
        ("blocks.0.moe.router.weight", (8, 128), torch.bfloat16),
        ("blocks.0.mixer.q_norm.weight", (32,), torch.bfloat16),
        ("rotary.cosine", (16, 32), torch.float32),
        ("rotary.sine", (16, 32), torch.float32),
    ):
        whole = fill(name, shape, dtype, math.prod(shape))
        # Each call is a disjoint part of one global tensor, as for DP shards.
        pieces = fill(name, shape, dtype, 113)
        torch.testing.assert_close(whole, pieces, rtol=0, atol=0)
        if name.startswith("rotary."):
            torch.testing.assert_close(whole, getattr(rotary, name.split(".")[1]))
        elif name.endswith("norm.weight"):
            assert torch.equal(whole, torch.ones_like(whole))
        else:
            assert abs(whole.float().std().item() - config.initializer_range) < 0.002


@pytest.mark.parametrize(
    ("family", "legacy"),
    [("qwen3moe", "w13"), ("qwen35moe", "w13"), ("olmoe", "w13_experts")],
)
def test_renamed_experts_preserve_the_original_random_stream(family, legacy):
    from localmotion.checkpoint.initialization import fill_generated

    config = PRESETS["tiny"]
    initialize = Initialize(family, config, seed=41)
    shape = (4, 8, 16)
    size = math.prod(shape)
    old_name = "blocks.0.moe." + legacy
    old = TensorChunk(old_name, shape, torch.float32, 0, size)
    expected = torch.empty(size)
    fill_generated(
        old,
        expected,
        seed=41,
        sample=lambda name, shape, start, stop, generator: torch.empty(
            stop - start
        ).normal_(std=config.initializer_range, generator=generator),
    )
    for name in (old_name, "blocks.0.moe.experts.gate_up_weight"):
        result = torch.empty_like(expected)
        initialize(TensorChunk(name, shape, result.dtype, 0, size), result)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_rank_local_calls_normalize_by_global_tokens_and_restore_cursor(tmp_path):
    values = np.arange(4097, dtype=np.uint32)
    values.tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 8192}))
    options = {
        "data": str(tmp_path),
        "sequence_length": 16,
        "sequences_per_step": 4,
        "sequences_per_example": 2,
    }
    first = Inputs(options, rank=0, world_size=2)
    second = Inputs(options, rank=1, world_size=2)
    for rank, source in enumerate((first, second)):
        examples = next(source)
        tokens = torch.cat([args[0].flatten() for args in examples["args"]])
        assert torch.equal(tokens, torch.arange(rank * 64, (rank + 1) * 64))
        assert all(kwargs["normalizer"] == 1 / 128 for kwargs in examples["kwargs"])
        restored = Inputs(options, rank=rank, world_size=2)
        restored.load_state_dict(source.state_dict())
        torch.testing.assert_close(next(source), next(restored))
