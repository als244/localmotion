"""An export can share executable bytes while preserving every original file."""

import hashlib
import json
import os
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from localmotion.artifacts.collection import (
    MEASUREMENT_FORMAT,
    PhaseCollection,
    write_collection,
)


def test_identical_executable_with_different_zip_headers_is_stored_once(tmp_path):
    payload = os.urandom(16384)
    names = ["rank-0.lm", "rank-1.lm"]
    for day, name in enumerate(names, 1):
        info = ZipInfo(
            "blobs/" + hashlib.sha256(payload).hexdigest(), (2020, 1, day, 0, 0, 0)
        )
        with ZipFile(tmp_path / name, "w") as inner:
            inner.writestr("artifact.json", name)
            inner.writestr(info, payload, compress_type=ZIP_DEFLATED)
    packed = tmp_path / "builds.lm"
    with ZipFile(packed, "x") as archive:
        write_collection(
            archive, tmp_path, names, {"format": MEASUREMENT_FORMAT, "version": 2}
        )
    assert packed.stat().st_size < sum((tmp_path / n).stat().st_size for n in names)
    with ZipFile(packed) as archive:
        files = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=3)
        parts = files.manifest["parts"]
        shared = set(parts[names[0]]) & set(parts[names[1]])
        assert any(
            archive.getinfo("parts/" + key).file_size >= len(payload) for key in shared
        )
        for name in names:
            original = (tmp_path / name).read_bytes()
            with files.open(name) as stream:
                assert stream.read(35) == original[:35]
                stream.seek(-23, os.SEEK_END)
                assert stream.read() == original[-23:]
                stream.seek(4)
                assert stream.read(0) == b"" and stream.read(17050) == original[4:]
                stream.seek(0)
                files.verify(name, stream)
        physical = {info.filename: archive.read(info) for info in archive.infolist()}

    key = max(shared, key=lambda k: len(physical["parts/" + k]))
    member = "parts/" + key
    physical[member] = bytes(len(physical[member]))
    with ZipFile(packed, "w") as archive:
        for member, value in physical.items():
            archive.writestr(member, value)
    with ZipFile(packed) as archive:
        files = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=3)
        with (
            files.open(names[0]) as stream,
            pytest.raises(ValueError, match="checksum"),
        ):
            files.verify(names[0], stream)


def test_original_named_members_can_still_be_read(tmp_path):
    name, data = "programs/a.lm", b"original"
    path = tmp_path / "old-measurements.zip"
    manifest = {
        "format": MEASUREMENT_FORMAT,
        "version": 1,
        "files": {
            name: {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        },
    }
    with ZipFile(path, "w") as archive:
        archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest))
    with ZipFile(path) as archive:
        files = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=2)
        with files.open(name) as stream:
            files.verify(name, stream)
            stream.seek(0)
            assert stream.read() == data
