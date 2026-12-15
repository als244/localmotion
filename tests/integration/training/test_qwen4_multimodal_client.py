"""The client reads local attachments, the service owns token expansion."""

import json
import sys
from unittest.mock import MagicMock

import pytest

from examples.client import qwen4_multimodal as demo
from localmotion_client import LoRA, Memory
from localmotion_client.messages import Image, Video, decode_messages
from localmotion_client.vision import image_text_build_candidates


def test_multimodal_update(monkeypatch, tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"photo")
    (tmp_path / "clip.mp4").write_bytes(b"clip")
    content = ["A", {"image": "photo.jpg"}, "B", {"video": "clip.mp4"}, "C"]
    for i, answer in enumerate(("first", "second")):
        (tmp_path / f"batch-{i}.json").write_text(
            json.dumps([{"content": content, "answer": answer}])
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["demo", "--url", "http://127.0.0.1:8000", "--data", ".", "--steps", "2"],
    )
    client = MagicMock()
    monkeypatch.setattr(demo, "ServiceClient", client)
    create = client.return_value.create_training_client
    create.return_value.session_id = "session"
    create.return_value.run_id = "run"
    training = create.return_value.result.return_value
    training.get_config.return_value.to_dict.return_value = {}
    result = training.step.return_value.result.return_value
    result.loss = 1.0
    result.record.to_dict.return_value = {}
    demo.main()

    request = create.call_args.kwargs
    assert request["model"].config["input_preset"] == "image_video_text"
    assert request["model"].lora == LoRA(rank=32, alpha=32)
    assert request["memory"] == Memory(24, 112)
    assert request["global_batch"].limits == {
        "max_sequences": 32,
        "max_sequence_length": 8192,
        "token_capacity": 8192,
        "visual_capacity": 7168,
        "max_images": 32,
    }
    assert request["build_candidates"] == image_text_build_candidates(
        microbatch_tokens=[8192],
        max_sequences_per_microbatch=32,
        max_sequence_length=8192,
        visual_capacity=7168,
        max_images=32,
    )
    for call, answer in zip(
        training.step.call_args_list, ("first", "second"), strict=True
    ):
        ((user, assistant),) = decode_messages(call.args[0])
        assert user.role == "user"
        assert user.content == ("A", Image(b"photo"), "B", Video(b"clip"), "C")
        assert assistant.role == "assistant"
        assert assistant.content == (answer,)
        assert call.kwargs["runtime_trace"] == (answer == "second")
    training.close.assert_called_once()


def test_batch_cannot_read_outside_directory(tmp_path):
    (tmp_path / "other.jpg").write_bytes(b"other")
    folder = tmp_path / "media"
    folder.mkdir()
    path = folder / "batch-1.json"
    path.write_text(
        json.dumps([{"content": [{"image": "../other.jpg"}], "answer": "A"}])
    )
    with pytest.raises(ValueError, match="inside the batch directory"):
        demo.load_batch(path)
