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
    side = spec.side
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


@pytest.mark.parametrize(
    "family", ["qwen35", "qwen35moe", "qwen4moe", "inkling2_mini", "glm53_flash"]
)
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
    if family == "glm53_flash":
        if not torch.cuda.is_available():
            pytest.skip("GLM KDA requires CUDA")
        model = model.cuda()
        inputs = {k: v.cuda() for k, v in inputs.items()}
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    result = model.token_features(**inputs)
    h = result["head_hidden"]
    with torch.no_grad():
        # Repack the image-bearing document at row zero. Positions and
        # compression groups must follow the document across the move.
        single = {
            **inputs,
            "tokens": inputs["tokens"][:, 3:],
            "sequence_lengths": inputs["sequence_lengths"][1:],
            "feature_row": inputs["feature_row"][3:],
        }
        if "mrope" in inputs:
            single["mrope"] = inputs["mrope"][:, 3:]
        alone = model.token_features(**single)["head_hidden"]
        torch.testing.assert_close(h[:, 3:], alone, atol=1e-5, rtol=1e-4)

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
        assert torch.equal(changed[:, :3], h[:, :3])
        if family == "glm53_flash":
            # KDA balances exponentials around one gate per subchunk.
            # The reference gate cancels mathematically, but its effects
            # on TF32 rounding can survive at earlier rows in that chunk.
            from mlops.dispatch import use_implementation

            with use_implementation(
                "kimi_delta_attention", "fla.kimi_delta_attention.chunk.ieee"
            ):
                before = model.token_features(**inputs)["head_hidden"]
                after = model.token_features(**{**inputs, "tiles": pixels})[
                    "head_hidden"
                ]
                assert torch.equal(before[:, :5], after[:, :5])
        else:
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@torch.no_grad()
@pytest.mark.parametrize("kind", ["inkling", "qwen", "glm"])
def test_compiled_encoder_preserves_patch_rows(kind):
    """Do not let a lowered scatter turn class and patch rows into aliases."""
    from localmotion_workloads.inputs.vision.tower import attach

    torch.manual_seed(700)
    spec = Vision(kind, 123, 128, 2, 1, 256, 8, 512, 128)
    decoder = torch.nn.Module()
    attach(decoder, SimpleNamespace(vision=vars(spec)))
    model = decoder.visual.eval().cuda()
    inputs = {
        k: v.cuda()
        for k, v in _inputs(spec).items()
        if k not in ("tokens", "sequence_lengths", "feature_row", "mrope")
    }
    reference = model(**inputs)
    if kind in ("qwen", "inkling"):
        from localmotion_workloads.components.text_allocations import CONTRACTS

        # Independent builds can select different reduction tiles if a norm
        # decomposes into the surrounding residual arithmetic.
        graph = torch.export.export(model, (), inputs, strict=False).graph
        norm = torch.ops.mlops.layer_norm_builtin_triton_fwd.default
        assert sum(node.target == norm for node in graph.nodes) == 2 * spec.layers + 1
        assert f"torch.ops.{norm}" in CONTRACTS
    compiled = torch.compile(model, fullgraph=True)
    output = compiled(**inputs)
    torch.testing.assert_close(output, compiled(**inputs), atol=0, rtol=0)
    # Fusing the surrounding BF16 pointwise operations can change rounding.
    assert (output.float() - reference).norm() < 0.03 * reference.float().norm()
    inputs["tiles"][0] = 0
    changed = compiled(**inputs)
    assert not torch.equal(output[:4], changed[:4])
    assert torch.equal(output[4:], changed[4:])
