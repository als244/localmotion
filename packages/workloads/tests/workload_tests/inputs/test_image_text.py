"""Per-document validation and packing for the prepared image adapters."""

from types import SimpleNamespace

import numpy as np
import pytest

from localmotion import parameter_summary
from localmotion_client import Model, Objective, Optimizer, TrainingSetup
from localmotion_workloads.inputs.vision import geometry
from localmotion_workloads.inputs.vision.config import Vision
from localmotion_workloads.models.families.inkling2_mini.training import Settings as Ink
from localmotion_workloads.models.families.qwen.qwen4moe.training import (
    Settings as Qwen,
)


def _pack(c, descriptors, tokens, used):
    text = np.asarray([3, 4, *tokens, 2, 3, 4, 0])
    fields = {geometry.TOKENS: text, geometry.IMAGES: np.asarray(descriptors)}

    def region(start, end, lo, hi, first, last):
        return SimpleNamespace(
            fields={
                geometry.TOKENS: (slice(start, end),),
                geometry.TILES: (slice(lo, hi),),
                geometry.IMAGES: (slice(first, last), slice(None)),
            }
        )

    records = [
        region(0, 2, 0, 0, 0, 0),
        region(2, 2 + len(tokens), 0, used, 0, len(descriptors)),
        region(
            2 + len(tokens),
            len(text) - 1,
            used,
            used,
            len(descriptors),
            len(descriptors),
        ),
    ]
    context = SimpleNamespace(
        routed=SimpleNamespace(fields=fields, owner=SimpleNamespace(regions=records))
    )
    metadata = {
        f.path: np.full(f.shape, f.padding, f.dtype)
        for f in geometry.fields(c, len(text), 8, 3)
    }
    geometry.fill(c, context, metadata)
    return {k[-1]: v for k, v in metadata.items()}


def test_interleaved_positions_restart_and_padding_isolated():
    c = Vision(**Qwen(input_preset="image_text").vision)
    p = c.image_token
    a = _pack(c, [[1, 2, 2, 64, 64], [6, 1, 2, 32, 64]], [7, p, p, p, p, 6, p, p, 8], 6)
    np.testing.assert_array_equal(
        a["feature_row"], [-1, -1, -1, 0, 1, 2, 3, -1, 4, 5, -1, -1, -1, -1, -1]
    )
    np.testing.assert_array_equal(
        a["mrope"],
        [
            [0, 1, 0, 1, 1, 1, 1, 3, 4, 4, 6, 0, 1, 2, 0],
            [0, 1, 0, 1, 1, 2, 2, 3, 4, 4, 6, 0, 1, 2, 0],
            [0, 1, 0, 1, 2, 1, 2, 3, 4, 5, 6, 0, 1, 2, 0],
        ],
    )
    np.testing.assert_array_equal(a["vision_offsets"], [0, 16, 24, 32, 32])
    np.testing.assert_array_equal(
        a["vision_positions"][:5], [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2]]
    )
    np.testing.assert_allclose(a["position_weights"][:24].sum(1), 1, rtol=1e-6)


def test_class_rows_and_partial_edge_pixels_are_local_to_the_image():
    c = Vision(**Ink(input_preset="image_text").vision)
    p = c.image_token
    a = _pack(c, [[0, 1, 2, 37, 43], [3, 1, 1, 12, 39]], [p, p, 7, p, 5], 3)
    np.testing.assert_array_equal(a["vision_offsets"], [0, 9, 14, 35, 35])
    np.testing.assert_array_equal(
        a["vision_positions"][[0, 1, 2, 3, 9, 10]],
        [[0, 0], [1, 1], [2, 1], [1, 2], [0, 0], [1, 1]],
    )
    np.testing.assert_array_equal(a["valid_pixels"][:3], [[37, 40], [37, 3], [12, 39]])
    np.testing.assert_array_equal(
        a["patch_indices"][:12], [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
    )
    np.testing.assert_array_equal(a["patch_source"][a["patch_indices"]], np.arange(32))
    np.testing.assert_array_equal(np.flatnonzero(a["patch_source"] < 0), [0, 9, 34])


@pytest.mark.parametrize("settings", [Ink, Qwen])
def test_empty_media_has_no_feature_reads(settings):
    c = Vision(**settings(input_preset="image_text").vision)
    a = _pack(c, np.empty((0, 5), np.int32), [2, 1], 0)
    assert (a["feature_row"] == -1).all()
    assert np.all(a["vision_offsets"][1:] == len(a["vision_positions"]))


@pytest.mark.parametrize(
    "record,slots",
    [
        ([1, 1, 2, 32, 64], 2),
        ([0, 1, 2, 32, 64], 1),
        ([0, 1, 1, 32, 32], 2),
        ([0, 1, 2, 31, 64], 2),
        ([0, 2**30, 2**30, 1, 1], 2),
        ([0, 1, 2, 32, 64], 3),
    ],
)
def test_invalid_spans_and_extra_rows_fail_before_model_execution(record, slots):
    c = Vision(**Qwen(input_preset="image_text").vision)
    with pytest.raises(ValueError, match="image"):
        _pack(c, [record], [c.image_token] * 2, slots)


@pytest.mark.parametrize(
    "family", ["qwen35", "qwen35moe", "qwen4moe", "inkling2_mini", "glm53_flash"]
)
def test_selectors_cannot_enable_tower_updates(family):
    workload = TrainingSetup(
        model=Model(
            family, config={"input_preset": "image_text"}, trainable=["visual.*"]
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
    )
    with pytest.raises(ValueError, match="frozen submodule"):
        parameter_summary(workload)


def test_interleaved_video_segments_have_separate_positions_and_full_coverage():
    c = Vision(**Qwen(input_preset="image_video_text").vision)
    i, v = c.image_token, c.video_token
    a = _pack(c, [[1, 1, 2, 32, 64], [4, 1, 2, 32, 64]], [3, i, i, 5, v, v, 6], 4)
    np.testing.assert_array_equal(a["vision_offsets"][:3], [0, 8, 16])
    np.testing.assert_array_equal(
        a["mrope"][:, 2:9],
        [[0, 1, 1, 3, 4, 4, 6], [0, 1, 1, 3, 4, 4, 6], [0, 1, 2, 3, 4, 5, 6]],
    )
    with pytest.raises(ValueError, match="placeholders"):
        _pack(c, [[0, 1, 2, 32, 64]], [i, v], 2)
    with pytest.raises(ValueError, match="placeholders"):
        _pack(c, np.empty((0, 5), np.int32), [v], 0)
    with pytest.raises(ValueError, match="video"):
        Ink(input_preset="image_video_text")


def test_glm_frame_pairs_share_image_tokens_without_changing_decoder_positions():
    from localmotion_workloads.models.families.glm.glm53_flash.training import Settings

    c = Vision(**Settings(input_preset="image_video_text").vision)
    assert c.tile_shape == (4, 3, 2, 14, 14)
    assert c.image_token == c.video_token
    p = c.image_token
    a = _pack(c, [[1, 1, 2, 28, 56], [4, 1, 1, 28, 28]], [3, p, p, 5, p, 6], 3)
    assert set(a) == {"feature_row", "vision_positions", "vision_offsets"}
    np.testing.assert_array_equal(a["vision_offsets"], [0, 8, 12, 32, 32])
    np.testing.assert_array_equal(a["feature_row"][2:8], [-1, 0, 1, -1, 2, -1])
    np.testing.assert_array_equal(
        a["vision_positions"][8:12], [[0, 0], [0, 1], [1, 0], [1, 1]]
    )
    with pytest.raises(ValueError, match="span"):
        _pack(c, [[0, 1, 1, 32, 32]], [p], 1)
