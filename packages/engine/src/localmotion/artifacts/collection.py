"""Store exact phase files with shared byte ranges across ranks and stages."""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import zipfile
from bisect import bisect_right
from collections.abc import Buffer, Collection, Iterator
from itertools import accumulate
from pathlib import Path
from typing import Any, BinaryIO, cast

from ._values import encoded

MEASUREMENT_FORMAT = "localmotion.operator_preparation-export"
BUILD_FORMAT = "localmotion.prebuilt"
VARIANTS_FORMAT = "localmotion.training-variants"
_BLOCK = 1 << 20
_MANIFEST_LIMIT = 16 << 20


def _blocks(path: Path) -> Iterator[bytes]:
    # Nested .lm files are ZIPs. Isolate compressed member data from local
    # headers whose timestamps and offsets can differ between builds.
    end = path.stat().st_size
    boundaries = {end}
    with path.open("rb") as reader:
        if path.suffix == ".lm" and zipfile.is_zipfile(reader):
            with zipfile.ZipFile(reader) as inner:
                for member in inner.infolist():
                    reader.seek(member.header_offset + 26)
                    name, extra = struct.unpack("<HH", reader.read(4))
                    start = member.header_offset + 30 + name + extra
                    boundaries.update((start, start + member.compress_size))
        reader.seek(0)
        for boundary in sorted(boundaries):
            if boundary > end:
                raise ValueError("phase file has invalid ZIP member bounds")
            while (remaining := boundary - reader.tell()) > 0:
                chunk = reader.read(min(remaining, _BLOCK))
                if not chunk:
                    raise ValueError("phase file changed during export")
                yield chunk
        if reader.read(1):
            raise ValueError("phase file changed during export")


def write_collection(
    archive: zipfile.ZipFile,
    root: Path,
    names: Collection[str],
    manifest: dict[str, Any],
) -> None:
    """Write each distinct range once, retaining the exact bytes of every file."""
    seen: set[str] = set()
    parts: dict[str, list[str]] = {}
    descriptions = {}
    for name in sorted(names):
        path = root / name
        size = 0
        checksum = hashlib.sha256()
        parts[name] = []
        for chunk in _blocks(path):
            key = hashlib.sha256(chunk).hexdigest()
            if key not in seen:
                archive.writestr(zipfile.ZipInfo(f"parts/{key}"), chunk)
                seen.add(key)
            parts[name].append(key)
            checksum.update(chunk)
            size += len(chunk)
        descriptions[name] = {"size_bytes": size, "sha256": checksum.hexdigest()}
    if "files" in manifest and descriptions != manifest["files"]:
        raise ValueError("preparation files changed during export")
    body = encoded({**manifest, "files": descriptions, "parts": parts})
    if len(body) > _MANIFEST_LIMIT:
        raise ValueError("phase export manifest exceeds its metadata bound")
    archive.writestr(zipfile.ZipInfo("manifest.json"), body)


class _JoinedParts(io.RawIOBase):
    """Seek over a logical file, verifying and caching one physical part at a time."""

    def __init__(self, archive: zipfile.ZipFile, keys: list[str]) -> None:
        self.archive = archive
        self.keys = keys
        self.ends = list(
            accumulate(archive.getinfo(f"parts/{k}").file_size for k in keys)
        )
        self.end = self.ends[-1] if self.ends else 0
        self.position = 0
        self.cached = -1
        self.data = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.end
        elif whence != io.SEEK_SET:
            raise ValueError("invalid seek mode")
        if offset < 0:
            raise ValueError("negative seek position")
        self.position = offset
        return offset

    def readinto(self, buffer: Buffer, /) -> int:
        target = memoryview(buffer).cast("B")
        written = 0
        while written < len(target) and self.position < self.end:
            index = bisect_right(self.ends, self.position)
            if self.cached != index:
                key = self.keys[index]
                self.data = self.archive.read(f"parts/{key}")
                expected = self.ends[index] - (self.ends[index - 1] if index else 0)
                if (
                    len(self.data) != expected
                    or hashlib.sha256(self.data).hexdigest() != key
                ):
                    raise ValueError("phase archive part failed its checksum")
                self.cached = index
            start = self.position - (self.ends[index] - len(self.data))
            count = min(len(target) - written, len(self.data) - start)
            target[written : written + count] = memoryview(self.data)[
                start : start + count
            ]
            written += count
            self.position += count
        return written


class PhaseCollection:
    """Seekable original files from a packed or legacy named-member ZIP."""

    def __init__(self, archive: zipfile.ZipFile, *, kind: str, max_files: int) -> None:
        self.archive = archive
        entries = {e.filename: e for e in archive.infolist()}
        if (
            len(entries) != len(archive.infolist())
            or "manifest.json" not in entries
            or entries["manifest.json"].file_size > _MANIFEST_LIMIT
            or any(e.compress_type != zipfile.ZIP_STORED for e in entries.values())
        ):
            raise ValueError("invalid phase export framing")
        self.manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(self.manifest, dict):
            raise ValueError("invalid phase export manifest")
        version = self.manifest.get("version")
        if (
            self.manifest.get("format") != kind
            or type(version) is not int
            or version not in (1, 2)
        ):
            raise ValueError("unsupported phase export")
        self.files = self.manifest["files"]
        if not isinstance(self.files, dict) or len(self.files) + 1 > max_files:
            raise ValueError("phase export exceeds its file-count envelope")
        self.parts: dict[str, list[str]] | None = self.manifest.get("parts")
        if version == 1:
            if self.parts is not None or set(entries) != {"manifest.json", *self.files}:
                raise ValueError("phase files differ from their manifest")
        elif not isinstance(self.parts, dict) or self.parts.keys() != self.files.keys():
            raise ValueError("packed phase files differ from their manifest")
        referenced = {"manifest.json"}
        for name, row in self.files.items():
            if (
                not isinstance(row, dict)
                or type(row.get("size_bytes")) is not int
                or not isinstance(row.get("sha256"), str)
                or re.fullmatch("[0-9a-f]{64}", row["sha256"]) is None
            ):
                raise ValueError("invalid phase file description")
            if self.parts is None:
                size = entries[name].file_size
            else:
                keys = self.parts[name]
                if not isinstance(keys, list):
                    raise ValueError("invalid phase file parts")
                size = 0
                for key in keys:
                    if (
                        not isinstance(key, str)
                        or re.fullmatch("[0-9a-f]{64}", key) is None
                    ):
                        raise ValueError("invalid phase part identity")
                    member = f"parts/{key}"
                    entry = entries.get(member)
                    if (
                        entry is None
                        or not 0 < entry.file_size <= _BLOCK
                        or entry.file_size != entry.compress_size
                    ):
                        raise ValueError("invalid phase archive part")
                    referenced.add(member)
                    size += entry.file_size
            if size != row["size_bytes"]:
                raise ValueError("phase file size differs from its manifest")
        if self.parts is not None and set(entries) != referenced:
            raise ValueError("phase archive members differ from their manifest")

    def open(self, name: str) -> BinaryIO:
        if self.parts is None:
            return cast(BinaryIO, self.archive.open(name))
        return io.BufferedReader(_JoinedParts(self.archive, self.parts[name]))

    def verify(
        self, name: str, stream: BinaryIO, target: BinaryIO | None = None
    ) -> None:
        checksum = hashlib.sha256()
        count = 0
        while chunk := stream.read(64 << 10):
            checksum.update(chunk)
            count += len(chunk)
            if target is not None:
                target.write(chunk)
        row = self.files[name]
        if count != row["size_bytes"] or checksum.hexdigest() != row["sha256"]:
            raise ValueError("phase file failed its content checksum")


def variant_collection(archive: zipfile.ZipFile, phase: str) -> PhaseCollection | None:
    """Read the index of a multi-variant phase file, or recognize a single artifact."""
    if "manifest.json" not in archive.namelist():
        return None
    info = archive.getinfo("manifest.json")
    if info.file_size > _MANIFEST_LIMIT:
        raise ValueError("phase manifest exceeds its metadata bound")
    manifest = json.loads(archive.read(info))
    if not isinstance(manifest, dict):
        raise ValueError("invalid phase manifest")
    if manifest.get("format") != VARIANTS_FORMAT:
        return None
    collection = PhaseCollection(archive, kind=VARIANTS_FORMAT, max_files=4097)
    rows = manifest.get("variants")
    saved_phase = manifest.get("phase")
    if saved_phase == "profile":  # Before this phase was named Measure.
        saved_phase = "measure"
    if (
        saved_phase != phase
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= (4096 if phase == "plans" else 256)
        or any(
            not isinstance(row, dict)
            or row.get("file") != f"variants/{index}.lm"
            or not isinstance(row.get("name"), str)
            or not row["name"].strip()
            for index, row in enumerate(rows)
        )
        or set(collection.files) != {row["file"] for row in rows}
        or len({row["name"] for row in rows}) != len(rows)
    ):
        raise ValueError(f"invalid {phase} variant index")
    return collection


def write_variants(
    destination: Path,
    phase: str,
    root: Path,
    variants: list[dict[str, Any]],
    *,
    max_bytes: int | None = None,
) -> None:
    """Join phase artifacts under root/variants by index and share common bytes."""
    limit = 4096 if phase == "plans" else 256
    if not 1 <= len(variants) <= limit:
        raise ValueError(
            f"a {phase} collection requires between 1 and {limit} variants"
        )
    rows = [{**row, "file": f"variants/{i}.lm"} for i, row in enumerate(variants)]
    from ._bounded_io import _BoundedWriter

    with destination.open("xb") as stream:
        try:
            with zipfile.ZipFile(
                stream if max_bytes is None else _BoundedWriter(stream, max_bytes),
                "w",
                allowZip64=True,
            ) as archive:
                write_collection(
                    archive,
                    root,
                    [row["file"] for row in rows],
                    {
                        "format": VARIANTS_FORMAT,
                        "version": 2,
                        "phase": phase,
                        "variants": rows,
                    },
                )
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
