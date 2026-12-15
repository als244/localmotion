"""Message transport needs no model, decoder libraries or device."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from localmotion_client import Datum
from localmotion_client.buffers import BufferBudget
from localmotion_client.messages import (
    Audio,
    Image,
    MessageBatch,
    Video,
    decode_messages,
    message_batch,
)
from localmotion_client.protocol.payload import MEDIA_TYPE, snapshot_batch
from localmotion_client.protocol.requests import (
    ArtifactRef,
    OperationRequest,
    RequestIdentity,
)


def test_portable_mixed_content_is_owned_and_contains_no_path(tmp_path):
    path = tmp_path / "example.png"
    path.write_bytes(b"local bytes")
    turns = [
        {"role": "system", "content": "read"},
        {
            "role": "user",
            "content": [Image.from_file(path), "here", Video(b"abc"), Audio(b"\x00")],
        },
        {"role": "assistant", "content": "ok"},
    ]
    batch = message_batch([turns])
    assert isinstance(batch, MessageBatch)
    path.unlink()
    with snapshot_batch(batch, BufferBudget(1 << 20)) as snapshot:
        assert bytes(path) not in b"".join(snapshot.chunks())
        (conversation,) = decode_messages(snapshot.datums)
        assert conversation[1].content == tuple(turns[1]["content"])
        assert conversation[2].content == ("ok",)
        request = OperationRequest(
            RequestIdentity("a", "b", 1, "c", 1, "d"),
            "step",
            ArtifactRef("a", snapshot.sha256, snapshot.size_bytes, MEDIA_TYPE),
            1,
        )
        assert "message_version" not in request.to_dict()
        raw = replace(request, message_version=1)
        assert OperationRequest.from_dict(raw.to_dict()) == raw
        with pytest.raises(ValueError, match="version"):
            replace(raw, message_version=2)


@pytest.mark.parametrize(
    "part", [b"", Path("server-file"), {"url": "https://example.org"}, None, []]
)
def test_unknown_content_cannot_trigger_reads(part):
    with pytest.raises(ValueError):
        message_batch([[{"role": "user", "content": [part]}]])


def test_rejects_truncated_trailing_malformed_and_mislabeled_payloads():
    (record,) = message_batch([[{"role": "user", "content": Image(b"picture")}]])
    data = record.inputs["messages"]
    for wrong in (
        data[:-1],
        np.append(data, np.uint8(1)),
        data.astype(np.int32),
        data[None, :],
        np.array([1, 0, 0, 0, 0], np.uint8),
    ):
        with pytest.raises(ValueError):
            decode_messages([Datum({"messages": wrong})])
    with pytest.raises(ValueError):
        decode_messages([Datum(record.inputs, {"weights": 1})])
    with pytest.raises(ValueError):
        message_batch([[{"role": "user", "content": "x" * (1 << 17)}]])
    with pytest.raises(ValueError):
        message_batch([[{"role": "user", "content": Image(b"x" * (16 << 20))}]])


def test_nonempty_byte_strings_and_ordered_batches_only():
    with pytest.raises(ValueError):
        Video(b"")
    with pytest.raises(ValueError):
        message_batch([])
    with pytest.raises(ValueError):
        message_batch([[{"role": "user", "content": ["a"] * 129}]])
