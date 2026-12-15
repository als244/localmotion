"""Codec boundaries and model-specific placement after generic message admission."""

import io
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from localmotion_client.messages import (
    Audio,
    Image,
    Video,
    decode_messages,
    message_batch,
)
from localmotion_workloads.inputs.vision import media, messages
from localmotion_workloads.inputs.vision.config import processor_files


def _config(root):
    pytest.importorskip("transformers")
    tk = pytest.importorskip("tokenizers")
    special = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tokenizer = tk.Tokenizer(
        tk.models.WordLevel(
            {"?": 0, "before": 1, "after": 2, "between": 3, "answer": 4, "old": 5},
            unk_token="?",
        )
    )
    tokenizer.pre_tokenizer = tk.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(special)
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "chat_template.jinja").write_text("""
        {% for turn in messages %}
        {% if turn.role=='user' %}{% for part in turn.content %}
        {% if part.type=='image' %}<|vision_start|><|image_pad|><|vision_end|>
        {% elif part.type=='video' %}<|vision_start|><|video_pad|><|vision_end|>
        {% else %} {{part.text}} {% endif %}
        {% endfor %}{% else %}{{turn.content}}{% endif %}
        {% endfor %}""")
    revision = processor_files(root)[0]
    return SimpleNamespace(
        model=SimpleNamespace(
            initialize=SimpleNamespace(reference=root),
            config={
                "vision": {"kind": "qwen", "image_token": 8, "video_token": 9},
                "processor_revision": revision,
            },
        ),
        inputs=SimpleNamespace(
            fields=[
                SimpleNamespace(
                    path=("inputs", "tiles"), shape=("visual", 4, 3, 2, 16, 16)
                )
            ]
        ),
    )


def _turns(parts):
    return decode_messages(
        message_batch(
            [
                [
                    {"role": "user", "content": "before"},
                    {"role": "assistant", "content": "old"},
                    {"role": "user", "content": parts},
                    {"role": "assistant", "content": "answer"},
                ]
            ]
        )
    )


def test_order_temporal_shape_and_loss_are_independent_of_input_kind(
    tmp_path, monkeypatch
):
    cfg = _config(tmp_path)
    monkeypatch.setattr(media, "image", lambda *_: np.full((256, 256, 3), 10, np.uint8))
    frames = np.stack([np.full((32, 64, 3), v, np.uint8) for v in (20, 30, 40, 50)])
    monkeypatch.setattr(media, "video", lambda *_: (frames, [0.2, 1.1]))
    turns = _turns(["before", Image(b"abc"), "between", Video(b"abc"), "after"])
    (d,) = messages.process(cfg, turns, None)
    tokens = d.inputs["tokens"]
    starts = d.inputs["images"][:, 0]
    assert tokens[starts].tolist() == [8, 9, 9]
    assert (
        np.flatnonzero(tokens == 1)[-1]
        < starts[0]
        < np.flatnonzero(tokens == 3)[0]
        < starts[1]
        < starts[2]
        < np.flatnonzero(tokens == 2)[0]
    )
    tiles = d.inputs["tiles"]
    assert tiles[0, 0, 0, :, 0, 0].tolist() == [10, 10]
    assert tiles[64, 0, 0, :, 0, 0].tolist() == [20, 30]
    assert tiles[66, 0, 0, :, 0, 0].tolist() == [40, 50]
    assert d.loss_inputs["target_tokens"][d.loss_inputs["loss_mask"]].tolist() == [4]


def test_media_policy_and_pins(tmp_path):
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="audio encoder"):
        messages.process(cfg, _turns([Audio(b"bytes")]), None)
    with pytest.raises(ValueError, match="reserved"):
        messages.process(cfg, _turns(["<|image_pad|>"]), None)
    cfg.model.config["vision"]["video_token"] = None
    with pytest.raises(ValueError, match="video"):
        messages.process(cfg, _turns([Video(b"bytes")]), None)
    # A warm tokenizer cannot bypass the revision check on a later request.
    before = messages._tokenizer.cache_info().hits
    messages.process(cfg, _turns(["after"]), None)
    assert messages._tokenizer.cache_info().hits == before + 1
    (tmp_path / "chat_template.jinja").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        messages.process(cfg, _turns(["after"]), None)


def test_image_decoder_enforces_pixel_limit_before_conversion():
    pil = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    pil.new("RGB", (9, 10), (9, 8, 7)).save(buf, format="PNG")
    rgb = media.image(buf.getvalue(), 90)
    assert rgb.shape == (10, 9, 3) and rgb[0, 0].tolist() == [9, 8, 7]
    with pytest.raises(ValueError):
        media.image(buf.getvalue(), 89)
    with pytest.raises(ValueError):
        media.image(b"bad", 1000)


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="video requires FFmpeg",
)
def test_video_samples_are_chronological_and_last_odd_sample_repeats(tmp_path):
    clip = tmp_path / "short.mp4"
    frames = np.stack(
        [np.full((32, 32, 3), v, np.uint8) for v in (0, 50, 100, 150, 200)]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "32x32",
            "-r",
            "2",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(clip),
        ],
        input=frames.tobytes(),
        check=True,
    )
    data = clip.read_bytes()
    pairs, times = media.video(data, media.MAX_PIXELS)
    assert pairs.shape == (6, 32, 32, 3) and times == [0.25, 1.25, 2.0]
    assert np.all(np.diff(pairs[:5].mean(axis=(1, 2, 3))) > 0)
    np.testing.assert_array_equal(pairs[-1], pairs[-2])
    with pytest.raises(ValueError):
        media.video(data, 1024)
    with pytest.raises(ValueError):
        media.video(b"bad", media.MAX_PIXELS)


def test_glm_video_sampling_matches_native_frame_period_at_boundaries():
    from fractions import Fraction

    from localmotion_workloads.inputs.vision import glm

    indices, timestamps = glm.sample(98, Fraction(49))
    assert indices == [0, 25, 50, 74]
    assert timestamps == [0.0, 50 / 49]


def test_glm_template_preserves_pairs_timestamps_and_supervised_answer(
    tmp_path, monkeypatch
):
    pytest.importorskip("transformers.models.glm5_next.image_processing_pil_glm5_next")
    from localmotion_workloads.inputs.vision import glm

    cfg = _config(tmp_path)
    template = tmp_path / "chat_template.jinja"
    template.write_text(
        template.read_text()
        .replace(
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<|begin_of_image|><|image|><|end_of_image|>",
        )
        .replace(
            "<|vision_start|><|video_pad|><|vision_end|>",
            "<|begin_of_video|><|video|><|end_of_video|>",
        )
    )
    tk = pytest.importorskip("tokenizers").Tokenizer.from_file(
        str(tmp_path / "tokenizer.json")
    )
    tk.add_special_tokens(
        [
            "<|image|>",
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|begin_of_video|>",
            "<|end_of_video|>",
            "0.0 seconds",
            "1.0 seconds",
        ]
    )
    tk.save(str(tmp_path / "tokenizer.json"))
    cfg.model.config.update(
        vision={"kind": "glm", "image_token": 10, "video_token": 10},
        processor_revision=processor_files(tmp_path)[0],
    )
    cfg.inputs.fields[0].shape = ("visual", 4, 3, 2, 14, 14)
    mono = np.full((111, 111, 3), 80, np.uint8)
    frames = np.stack([np.full_like(mono, x) for x in (10, 20, 30, 40)])
    monkeypatch.setattr(media, "image", lambda *_: mono)

    def read(*_, sample):
        indices, times = sample(60, 30)
        assert indices == [0, 15, 30, 45]
        return frames, times

    monkeypatch.setattr(media, "video", read)
    (d,) = messages.process(
        cfg, _turns(["before", Video(b"a"), "between", Image(b"b"), "after"]), None
    )
    tokens = d.inputs["tokens"]
    first, second, still = d.inputs["images"][:, 0]
    assert tokens[first - 2 : first].tolist() == [13, 11]
    assert tokens[first + 16 : second].tolist() == [12, 15, 11]
    assert tokens[second + 16 : second + 19].tolist() == [12, 16, 14]
    assert tokens[still - 1] == 11
    tiles = d.inputs["tiles"]
    assert tiles[::16, 0, 0, :, 0, 0].tolist() == [[10, 20], [30, 40], [80, 80]]
    assert tiles[-1, -1, :, :, -1, -1].sum() == 0
    assert d.loss_inputs["target_tokens"][d.loss_inputs["loss_mask"]].tolist() == [4]
    with pytest.raises(ValueError, match="half a second"):
        glm.sample(2, 30)
