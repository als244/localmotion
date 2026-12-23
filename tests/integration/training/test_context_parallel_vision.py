"""CP partitions projected decoder rows while preserving complete visual grids."""

import os
import subprocess
import sys
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mlops.context_parallel import ContextGroup

from localmotion.training.components import load_registry
from localmotion.training.inputs.materialize import materialize_buffer
from localmotion.training.inputs.routing import route_buffer
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import BatchConfig, LoRA, Memory, Model, Objective, Optimizer
from localmotion_client.buffers import BufferBudget
from localmotion_client.inputs.packing import pack_batch
from localmotion_client.inputs.shapes import PackingSchedule
from localmotion_client.inputs.validation import validate_batch
from localmotion_client.parallelism import context_parallel, data_parallel
from localmotion_client.protocol.payload import snapshot_batch
from localmotion_client.vision import image_text_batch, image_text_build_candidates


def _setup(family, size, preset):
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=Model(
            family, config={"input_preset": preset}, lora=LoRA(rank=8, alpha=8)
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 64,
                "max_sequence_length": 64,
                "max_sequences": 4,
                "visual_capacity": 8,
                "max_images": 3,
            }
        ),
        operations={"step": ["logprobs"]},
        memory=Memory(4, 1),
        build_candidates=image_text_build_candidates(
            microbatch_tokens=[64],
            max_sequences_per_microbatch=4,
            max_sequence_length=64,
            visual_capacity=8,
            max_images=3,
            parallelism=[context_parallel(data_parallel(size), size=size)],
        ),
    )
    inventory = capture_inventory(prepare_layouts(setup))
    bindings = {
        t.binding.inputs.layout.logical_rank: t.binding.inputs
        for t in inventory.templates.values()
    }
    assert set(bindings) == set(range(size))
    return setup.config, bindings


def _pack(config, bindings, batch):
    schema, limits = config.inputs, config.batches[0]
    placement = config.parallelism.inputs
    schedule = PackingSchedule("vision", [[bindings[0].layout.buffer]])
    budget = BufferBudget(8 << 20, max_requests=5)
    result = []
    with snapshot_batch(batch, budget) as snapshot:
        packed = pack_batch(
            validate_batch(snapshot, schema, limits),
            schema,
            limits,
            placement,
            schedule,
            groups=[tuple(range(len(batch)))],
        )
        with materialize_buffer(packed, schema, 0, budget) as owner:
            for rank in range(len(bindings)):
                binding = bindings[rank]
                with binding.adapt(
                    route_buffer(owner, placement, rank), budget
                ) as frame:
                    fields = {p[-1]: v.copy() for p, v in frame.fields.items()}
                    for name, lookup in binding.adapter.row_lookups.items():
                        fields[name] = lookup.indices(frame.fields).reshape(
                            1, fields["tokens"].size, -1
                        )
                    result.append(fields)
    assert budget.used == (0, 0)
    return result


def _batch(split):
    spec = split.model.config["vision"]
    side = {"qwen": 32, "glm": 28, "inkling": 40}[spec["kind"]]
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, size=(2 * side, 2 * side, 3), dtype=np.uint8)
    first = spec["video_token"] or spec["image_token"]
    segment = np.stack([image, 255 - image]) if spec["video_token"] else image
    # The second document starts at row 3. Its first visual span straddles
    # the rank cut at row 32, and the second lies wholly on worker one.
    return image_text_batch(
        split,
        [
            [7, 1, 2, 3],
            [4] * 27 + [first] + [5] * 6 + [spec["image_token"]] + [6] * 12,
            [1, 2, 3, 4],
        ],
        [[], [segment, image], []],
        # Only supervise the answer on worker one.
        loss_masks=[[False] * 4, [False] * 35 + [True] * 12, [False] * 4],
    )


@pytest.mark.parametrize(
    ("family", "size"),
    [
        ("qwen35", 2),
        ("qwen35moe", 2),
        ("qwen4moe", 2),
        ("inkling2_mini", 2),
        ("inkling2_mini", 4),  # The outer workers have no visual rows.
        ("glm53_flash", 2),
    ],
)
def test_packed_vision_decoder_ownership(family, size):
    preset = "image_text" if family == "inkling2_mini" else "image_video_text"
    single, base = _setup(family, 1, preset)
    split, peers = _setup(family, size, preset)
    assert {
        p.path for p in split.parallelism.inputs.fields if p.mode == "replicate"
    } == {("inputs", "tiles"), ("inputs", "images")}
    batch = _batch(split)
    (reference,) = _pack(single, base, batch)
    local = _pack(split, peers, batch)
    assert reference["feature_row"][30:34].tolist() == [0, 1, 2, 3]
    assert reference["feature_row"][40:44].tolist() == [4, 5, 6, 7]
    width = 64 // size
    for rank, fields in enumerate(local):
        rows = slice(rank * width, (rank + 1) * width)
        for key, value in reference.items():
            if (
                key in ("tokens", "weights", "loss_mask", "target_tokens")
                or key in base[0].adapter.row_lookups
            ):
                value = value[:, rows]
            elif key == "feature_row":
                value = value[rows]
            elif key == "mrope" and family != "qwen4moe":
                value = value[:, rows]
            np.testing.assert_array_equal(fields[key], value, err_msg=key)
        np.testing.assert_array_equal(
            fields["context_boundaries"], (np.arange(size + 1) - rank) * width
        )
    if family == "qwen4moe":
        assert base[0].adapter.row_lookups
        np.testing.assert_array_equal(
            local[1]["context_history"], reference["tokens"][:, 30:32]
        )


def test_split_image_validates_the_complete_placeholder_span():
    config, peers = _setup("qwen35", 2, "image_video_text")
    batch = _batch(config)
    # Document offset 30 is logical row 33, outside worker zero's shard.
    batch[1].inputs["tokens"][30] = 4
    with pytest.raises(ValueError, match="image span must cover image placeholders"):
        _pack(config, {0: peers[0]}, batch)


def _check_decoder(family, rank, device):
    torch.manual_seed(42)
    preset = "image_text" if family == "inkling2_mini" else "image_video_text"
    single, base = _setup(family, 1, preset)
    split, peers = _setup(family, 2, preset)
    batch = _batch(split)
    (ref,) = _pack(single, base, batch)
    local = _pack(split, peers, batch)[rank]
    model = (
        load_registry(["localmotion-workloads"])
        .resolve_model(single.model.name, settings=single.model)
        .create()
        .to(device)
    )
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(not p.requires_grad for p in model.visual.parameters())

    def run(inputs):
        excluded = {
            "weights",
            "target_tokens",
            "loss_mask",
            *base[0].adapter.row_lookups,
        }
        args = {
            k: torch.from_numpy(v).to(device)
            for k, v in inputs.items()
            if k not in excluded
        }
        result = model.token_features(**args)
        logits = result["head"](result["head_hidden"]).float()
        target = torch.from_numpy(
            np.where(inputs["loss_mask"], inputs["target_tokens"], -100)
        ).to(device)
        loss = torch.nn.functional.cross_entropy(logits[0], target[0], reduction="sum")
        grads = torch.autograd.grad(loss, params)
        return logits.detach(), torch.cat([g.flatten().float() for g in grads])

    expected, full = run(ref)
    actual, grad = run(local)
    dist.all_reduce(grad)
    expected = expected.chunk(2, dim=1)[rank]
    logit_error = (actual - expected).norm() / expected.norm()
    grad_error = (grad - full).norm() / full.norm()
    assert logit_error < 0.02, (family, rank, logit_error)
    assert grad_error < 0.03, (family, grad_error)
    return float(logit_error), float(grad_error)


def _workers(rank, url, device):
    torch.set_num_threads(1)
    families = ["qwen35", "qwen35moe", "inkling2_mini", "qwen4moe"]
    if device == "cuda":
        torch.cuda.set_device(rank)
        families.append("glm53_flash")
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=url,
        world_size=2,
        rank=rank,
        timeout=timedelta(minutes=5),
    )
    try:
        with ContextGroup("context", dist.group.WORLD):
            for family in families:
                _check_decoder(family, rank, device)
    finally:
        dist.destroy_process_group()


def test_vision_logits_and_gradients_on_cpu(tmp_path):
    mp.spawn(_workers, args=((tmp_path / "group").as_uri(), "cpu"), nprocs=2)


@pytest.mark.cuda
@pytest.mark.slow
def test_vision_logits_and_gradients_on_two_gpus():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    # Use ordinary worker interpreters. A multiprocessing child can wait
    # for its own compiler pool before the pool's exit handler gets to run.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            __file__,
        ],
        check=True,
        timeout=900,
    )


if __name__ == "__main__":
    _workers(int(os.environ["LOCAL_RANK"]), "env://", "cuda")
