"""Prepared image training only needs NumPy on the client."""

from types import SimpleNamespace

import numpy as np
import pytest

from localmotion_client import BatchConfig, Datum, Model
from localmotion_client.buffers import BufferBudget
from localmotion_client.inputs.validation import validate_batch
from localmotion_client.protocol.inputs import Capacity, InputSchema, TensorField
from localmotion_client.protocol.payload import snapshot_batch
from localmotion_client.vision import image_text_batch, image_text_build_candidates


def config(*shape):
    return SimpleNamespace(
        model=Model("fixture", config={"vision": {"image_token": 9}}),
        inputs=InputSchema(
            [TensorField(("inputs", "tiles"), "uint8", ("visual", *shape), "pack", 0)],
            [],
        ),
    )


def test_subpatch_order_label_shift_and_global_normalization():
    cfg = config(4, 3, 16, 16)
    rgb = np.arange(32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    first, second = image_text_batch(
        cfg,
        [[1, 9, 4, 9, 5], [6, 7, 8]],
        [[rgb, rgb[:, :32]], []],
        loss_masks=[[0, 1, 1, 1, 1], [1, 0, 1]],
    )
    np.testing.assert_array_equal(first.inputs["tokens"], [1, 9, 9, 4, 9])
    np.testing.assert_array_equal(
        first.inputs["images"], [[1, 1, 2, 32, 64], [4, 1, 1, 32, 32]]
    )
    np.testing.assert_array_equal(first.loss_inputs["target_tokens"], [9, 9, 4, 9, 5])
    np.testing.assert_array_equal(first.loss_inputs["loss_mask"], [0, 0, 1, 0, 1])
    np.testing.assert_array_equal(second.loss_inputs["loss_mask"], [0, 1])
    for d in [first, second]:
        np.testing.assert_allclose(d.loss_inputs["weights"], 1 / 3)
    assert first.inputs["tiles"].dtype == np.uint8
    np.testing.assert_array_equal(
        first.inputs["tiles"][1, 2], rgb[16:, 32:48].transpose(2, 0, 1)
    )
    assert second.inputs["tiles"].shape == (0, 4, 3, 16, 16)
    assert second.inputs["images"].shape == (0, 5)


def test_partial_edge_tile_preserves_original_extent():
    rgb = np.full((39, 42, 3), 127, dtype=np.uint8)
    (d,) = image_text_batch(config(40, 40, 3), [[1, 9, 3]], [[rgb]])
    np.testing.assert_array_equal(d.inputs["images"], [[1, 1, 2, 39, 42]])
    np.testing.assert_array_equal(d.inputs["tiles"][1, :39, :2], 127)
    assert not d.inputs["tiles"][1, :, 2:].any()
    assert not d.inputs["tiles"][1, 39].any()


def test_invalid_images_and_incomplete_spans():
    cfg = config(4, 3, 16, 16)
    rgb = np.zeros((32, 32, 3), np.uint8)
    for seq, imgs in [
        ([1, 9], [rgb]),
        ([1, 2], [rgb]),
        ([1, 9, 2], []),
        ([1, 9, 2], [rgb[:31]]),
        ([1, 9, 2], [rgb.astype(np.float32)]),
    ]:
        with pytest.raises(ValueError):
            image_text_batch(cfg, [seq], [imgs])


@pytest.mark.parametrize(
    "vision, field",
    [
        (True, "resolved image_text settings"),
        ({"video_token": 8}, "image_token"),
        ({"image_token": "9"}, "image_token"),
        ({"image_token": 9, "video_token": False}, "video_token"),
    ],
)
def test_invalid_vision_settings_name_the_missing_or_invalid_field(vision, field):
    cfg = config(4, 3, 16, 16)
    cfg.model = Model("fixture", config={"vision": vision})
    with pytest.raises(ValueError, match=field):
        image_text_batch(cfg, [[1, 2]], [[]])


@pytest.mark.parametrize("side", ["symbolic", 0])
def test_even_an_image_free_document_needs_resolved_tile_dimensions(side):
    with pytest.raises(ValueError, match=r"inputs\.tiles dimension"):
        image_text_batch(config(4, 3, side, side), [[1, 2]], [[]])


def test_missing_tile_field_fails_before_packing():
    cfg = config(4, 3, 16, 16)
    cfg.inputs = InputSchema([TensorField(("inputs", "tokens"), "int32")], [])
    with pytest.raises(ValueError, match=r"inputs\.tiles shape"):
        image_text_batch(cfg, [[1, 2]], [[]])


def test_exact_dtype_is_opt_in_and_survives_transport():
    field = TensorField(("inputs", "encoded"), "uint8", (3,), exact_dtype=True)
    assert TensorField.from_dict(field.to_dict()) == field
    assert "exact_dtype" not in TensorField(("x",), "uint8").to_dict()
    schema = InputSchema([field], [Capacity("rows", "items", "count")])
    budget = BufferBudget(1 << 20, max_requests=1)
    with (
        snapshot_batch(
            [Datum({"encoded": np.ones(3, dtype=np.float32)})], budget
        ) as snap,
        pytest.raises(ValueError, match="expected uint8"),
    ):
        validate_batch(snap, schema, BatchConfig(limits={"rows": 1}))


def test_image_build_limits_do_not_multiply_decoder_rows():
    bc = image_text_build_candidates(
        microbatch_tokens=[256],
        max_sequence_length=128,
        max_sequences_per_microbatch=4,
        visual_capacity=37,
        max_images=5,
    )
    assert bc.cases[0].microbatch_size == 256
    assert bc.microbatch_limits["visual_capacity"] == 37
    assert bc.microbatch_limits["max_images"] == 5


def test_temporal_patch_order_and_still_expansion():
    cfg = config(4, 3, 2, 16, 16)
    cfg.model = Model(
        "fixture", config={"vision": {"image_token": 9, "video_token": 8}}
    )
    image = np.arange(32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    pair = np.stack((image, 255 - image))
    (d,) = image_text_batch(cfg, [[3, 9, 2, 8, 1]], [[image, pair]])
    tiles = d.inputs["tiles"]
    assert tiles.shape == (4, 4, 3, 2, 16, 16)
    np.testing.assert_array_equal(tiles[:2, :, :, 0], tiles[:2, :, :, 1])
    np.testing.assert_array_equal(tiles[:2, :, :, 0], tiles[2:, :, :, 0])
    np.testing.assert_array_equal(tiles[2:, :, :, 1], 255 - tiles[2:, :, :, 0])
    np.testing.assert_array_equal(d.inputs["tokens"], [3, 9, 9, 2, 8, 8])
    np.testing.assert_array_equal(d.loss_inputs["loss_mask"], [0, 0, 1, 0, 0, 1])
    with pytest.raises(ValueError, match="two RGB"):
        image_text_batch(cfg, [[3, 8, 1]], [[image]])
    with pytest.raises(ValueError, match="RGB"):
        image_text_batch(cfg, [[3, 9, 1]], [[pair]])
