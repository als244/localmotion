"""Packed image and language training through the installed components."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from localmotion.training.components import load_registry
from localmotion_client import LoRA, Model
from localmotion_workloads.inputs.vision import geometry
from localmotion_workloads.inputs.vision.config import Vision


def _inputs(spec):
    side = 40 if spec.cls else 32
    # A non-aligned first document exercises Qwen4 group-start offsets.
    tokens = [1, 5, 6, 2, 4, *([spec.image_token] * 4), 6, 7]
    records = []
    for start, end, tiles, images in ((0, 3, 0, 0), (3, 11, 4, 1)):
        records.append(
            SimpleNamespace(
                fields={
                    geometry.TOKENS: (slice(start, end),),
                    geometry.TILES: (slice(0, tiles),),
                    geometry.IMAGES: (slice(0, images),),
                }
            )
        )
    fields = {
        geometry.TOKENS: np.array(tokens),
        geometry.IMAGES: np.array([[2, 2, 2, side * 2, side * 2]]),
    }
    arrays = {
        f.path: np.full(f.shape, f.padding, dtype=f.dtype)
        for f in geometry.fields(spec, len(tokens), 6, 2)
    }
    routed = SimpleNamespace(fields=fields, owner=SimpleNamespace(regions=records))
    geometry.fill(spec, SimpleNamespace(routed=routed), arrays)
    return dict(
        tokens=torch.tensor([tokens]),
        sequence_lengths=torch.tensor([3, 8], dtype=torch.int32),
        tiles=torch.randint(0, 256, (6, *spec.tile_shape), dtype=torch.uint8),
        **{k[-1]: torch.from_numpy(v) for k, v in arrays.items()},
    )


@pytest.mark.parametrize("family", ["qwen35", "qwen35moe", "qwen4moe", "inkling2_mini"])
def test_packed_image_changes_only_its_document_and_updates_decoder(family):
    torch.manual_seed(448)
    spec = Model(
        family, config={"input_preset": "image_text"}, lora=LoRA(rank=8, alpha=8)
    )
    component = load_registry(["localmotion-workloads"]).resolve_model(
        family, settings=spec
    )
    model = component.create()
    inputs = _inputs(Vision(**component.config["vision"]))
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    result = model.token_features(**inputs)
    h = result["head_hidden"]
    with torch.no_grad():
        pixels = inputs["tiles"].clone()
        pixels[4:] = 0
        torch.testing.assert_close(
            model.token_features(**{**inputs, "tiles": pixels})["head_hidden"],
            h,
            atol=0,
            rtol=0,
        )
        pixels[:4] = 0
        changed = model.token_features(**{**inputs, "tiles": pixels})["head_hidden"]
        assert torch.equal(changed[:, :5], h[:, :5])
        assert not torch.equal(changed[:, 5:], h[:, 5:])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0)
    loss = result["head"](h).float().square().mean()
    loss.backward()
    assert all(
        not p.requires_grad and p.grad is None for p in model.visual.parameters()
    )
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable)
    optimizer.step()
    changed = {
        n for n, p in model.named_parameters() if not torch.equal(original[n], p)
    }
    assert changed and all("lora" in n for n in changed)
    assert all(p not in optimizer.state for p in model.visual.parameters())
