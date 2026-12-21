"""Portable chat inputs. Media is always inline, never a server path or URL."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np

from .datum import Datum
from .protocol.tensors import TensorPayload

MAX_BYTES = 16 << 20
MAX_RECORDS = 128
_MAX_HEADER = 64 << 10
_MAX_PARTS = 128


@dataclass(frozen=True)
class Media:
    """One encoded attachment. Use Image, Video or Audio with bytes or from_file."""

    data: bytes
    kind: ClassVar[str]

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not 0 < len(self.data) <= MAX_BYTES:
            raise ValueError("expected nonempty encoded media bytes up to 16 MiB")

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        """Read a local file on the caller's machine, with a bounded read.

        Parameters
        ----------
        path : str or Path
            Path to an encoded attachment on the submitting machine.

        Returns
        -------
        Media
            Inline bytes tagged with the selected media type.
        """
        with Path(path).open("rb") as stream:
            return cls(stream.read(MAX_BYTES + 1))


class Image(Media):
    """An encoded image, for example JPEG or PNG.

    Parameters
    ----------
    data : bytes
        An encoded still image.
    """

    kind = "image"


class Video(Media):
    """An encoded video clip. Workloads choose their temporal sampling.

    Parameters
    ----------
    data : bytes
        An encoded video including its container.
    """

    kind = "video"


class Audio(Media):
    """An encoded audio attachment for workloads with an audio processor.

    Parameters
    ----------
    data : bytes
        An encoded audio recording.
    """

    kind = "audio"


_MEDIA = {kind.kind: kind for kind in (Image, Video, Audio)}


@dataclass(frozen=True)
class Message:
    """One ordered turn after portable input validation."""

    role: str
    content: tuple[str | Media, ...]

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant") or not self.content:
            raise ValueError("expected a system, user or assistant role with content")
        for part in self.content:
            if type(part) not in (Image, Video, Audio) and not (
                isinstance(part, str) and part
            ):
                raise ValueError("expected text, Image, Video or Audio content")


class MessageBatch(tuple[Datum, ...]):
    """Inline messages to be processed once by the installed workload."""


def _encode(conversation: Iterable[Mapping[str, Any]], available: int) -> bytes:
    header = []
    blobs = []
    count = size = 0
    for turn in conversation:
        if not isinstance(turn, Mapping) or set(turn) != {"role", "content"}:
            raise ValueError("each message needs exactly role and content")
        body = turn["content"]
        if isinstance(body, (str, Media)):
            body = (body,)
        if not isinstance(body, Sequence) or count + len(body) > _MAX_PARTS:
            raise ValueError("expected at most 128 ordered parts per conversation")
        message = Message(turn["role"], tuple(body))
        parts: list[str | list[str | int]] = []
        for part in message.content:
            count += 1
            if isinstance(part, str):
                size += len(part)
                if size > _MAX_HEADER:
                    raise ValueError("message text exceeds the metadata limit")
                parts.append(part)
            else:
                parts.append([part.kind, len(part.data)])
                blobs.append(part.data)
        header.append([message.role, parts])
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    if (
        not header
        or len(raw) > _MAX_HEADER
        or 4 + len(raw) + sum(map(len, blobs)) > available
    ):
        raise ValueError("empty conversation or message batch exceeds its byte limit")
    return b"".join((len(raw).to_bytes(4, "little"), raw, *blobs))


def message_batch(conversations: Iterable[Iterable[Mapping[str, Any]]]) -> MessageBatch:
    """Create one global batch of conversations for a training request.

    Each conversation is a list of role/content mappings. Content is text, an
    encoded attachment or an ordered list of both. The service applies the
    installed model's chat template, processing and target policy before packing.
    Up to 128 conversations and 16 MiB in total are allowed per call.

    Parameters
    ----------
    conversations : iterable of iterables of mappings
        One ordered list of role and content turns per example.

    Returns
    -------
    MessageBatch
        A complete submission for ``step``, ``forward_backward`` or ``forward``.
    """
    records: list[Datum] = []
    available = MAX_BYTES
    for turns in conversations:
        if len(records) >= MAX_RECORDS:
            raise ValueError("too many conversations")
        data = _encode(turns, available)
        available -= len(data)
        records.append(Datum({"messages": np.frombuffer(data, np.uint8)}))
    if not records:
        raise ValueError("empty message batch")
    return MessageBatch(records)


def _decode(datum: Datum) -> tuple[Message, ...]:
    if datum.loss_inputs or set(datum.inputs) != {"messages"}:
        raise ValueError("expected one inline message field")
    data = datum.inputs["messages"]
    if isinstance(data, TensorPayload):
        data = data.array()
    if not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.ndim != 1:
        raise ValueError("expected a byte vector")
    raw = memoryview(data)
    n = int.from_bytes(raw[:4], "little")
    offset = 4 + n
    if not 0 < n <= _MAX_HEADER or offset > len(raw):
        raise ValueError("invalid message header length")
    header = json.loads(bytes(raw[4:offset]).decode("utf-8"))
    if not isinstance(header, list) or not header or len(header) > _MAX_PARTS:
        raise ValueError("invalid conversation")
    turns = []
    count = 0
    for turn in header:
        if (
            not isinstance(turn, list)
            or len(turn) != 2
            or not isinstance(turn[1], list)
        ):
            raise ValueError("invalid message")
        role, parts = turn
        count += len(parts)
        if count > _MAX_PARTS:
            raise ValueError("too many message parts")
        content: list[str | Media] = []
        for part in parts:
            if isinstance(part, str):
                content.append(part)
            else:
                if not isinstance(part, list) or len(part) != 2:
                    raise ValueError("invalid media descriptor")
                kind, length = part
                if (
                    not isinstance(kind, str)
                    or kind not in _MEDIA
                    or type(length) is not int
                    or not 0 < length <= len(raw) - offset
                ):
                    raise ValueError("invalid media kind or extent")
                content.append(_MEDIA[kind](bytes(raw[offset : offset + length])))
                offset += length
        turns.append(Message(role, tuple(content)))
    if offset != len(raw):
        raise ValueError("unexpected trailing media")
    return tuple(turns)


def decode_messages(datums: Sequence[Datum]) -> tuple[tuple[Message, ...], ...]:
    """Validate an owned upload before handing content to a workload."""
    if not 0 < len(datums) <= MAX_RECORDS:
        raise ValueError("invalid message count")
    try:
        return tuple(_decode(record) for record in datums)
    except RecursionError as error:
        raise ValueError("invalid message nesting") from error


__all__ = [
    "Audio",
    "Image",
    "Media",
    "Message",
    "MessageBatch",
    "Video",
    "message_batch",
]
