"""Share verified code and immutable Program sections across measured captures."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

from ._values import digest


@dataclass
class _Collection:
    blobs: dict[str, bytes] = field(default_factory=dict)
    sections: dict[tuple[str, str, str], Any] = field(default_factory=dict)


_collection: ContextVar[_Collection | None] = ContextVar(
    "measurement_collection", default=None
)


@contextmanager
def reading_collection() -> Iterator[None]:
    token = _collection.set(_Collection())
    try:
        yield
    finally:
        _collection.reset(token)


def verified_blob(checksum: str, payload: bytes) -> bytes:
    collection = _collection.get()
    if collection is None:
        return payload
    return collection.blobs.setdefault(checksum, payload)


def read_section[T](
    category: str, name: str, value: Any, read: Callable[[Any], T]
) -> T:
    collection = _collection.get()
    if collection is None:
        return read(value)
    key = category, name, digest(value)
    if key not in collection.sections:
        collection.sections[key] = read(value)
    return cast(T, collection.sections[key])


def reading_sections() -> bool:
    return _collection.get() is not None
