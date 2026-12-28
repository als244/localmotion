"""Read local checkpoints using bounded metadata or optional full-content pins."""

import hashlib
import json
import stat
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from localmotion.checkpoint.file_digest import (
    file_identity,
    settled_identity,
    sha256_file,
)
from localmotion.diagnostics.progress import phase

from . import headers, weight_files
from .hub import read_config


def accepts(reference):
    return isinstance(reference, str) and Path(reference).is_absolute()


def revision(manifest):
    shards = [file for file in manifest if weight_files.shard_name(file.name)]
    structural = [isinstance(file, weight_files.LocalShard) for file in shards]
    if any(structural) and not all(structural):
        raise ValueError("local checkpoint mixes metadata and content pins")
    if any(
        isinstance(file, weight_files.WeightFile) and len(file.checksum) != 64
        for file in manifest
    ):
        raise ValueError("local checkpoint content pins require SHA256 checksums")
    value = [asdict(file) for file in sorted(manifest, key=lambda file: file.name)]
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    prefix = "local-metadata:" if any(structural) else "local-sha256:"
    return prefix + hashlib.sha256(payload).hexdigest()


def _identity(path):
    facts = path.stat()
    if not stat.S_ISREG(facts.st_mode):
        raise ValueError(f"local checkpoint requires a regular file: {path.name}")
    return file_identity(facts)


def _checksum(directory, file):
    return weight_files.WeightFile(
        file.name, file.size, sha256_file(directory / file.name, file.size)
    )


def _check_unchanged(directory, before):
    if any(_identity(directory / name) != facts for name, facts in before.items()):
        raise ValueError("local checkpoint changed during initialization")


def _check_files(directory, manifest, before, header_digests, *, verify_payloads):
    for file in manifest:
        facts = before[file.name]
        if facts[2] != file.size:
            raise ValueError(f"local checkpoint file size differs: {file.name}")
        if isinstance(file, weight_files.LocalShard):
            if (
                facts[3] != file.mtime_ns
                or header_digests[file.name] != file.header_sha256
            ):
                raise ValueError(
                    f"local checkpoint shard metadata differs: {file.name}"
                )
        elif verify_payloads and len(file.checksum) != 64:
            weight_files.verify(directory / file.name, file)
        elif (verify_payloads or not weight_files.shard_name(file.name)) and (
            sha256_file(directory / file.name, file.size) != file.checksum
        ):
            raise ValueError(f"local checkpoint checksum differs: {file.name}")


def describe(reference, known=None, *, verify_checksums=False):
    """Pin local file metadata. Full-content pins remain strict on every load."""
    if not accepts(reference):
        raise ValueError("local checkpoint reference must be an absolute server path")
    directory = Path(reference).resolve(strict=True)
    names = ["config.json"]
    config_path = directory / "config.json"
    config_identity = _identity(config_path)
    metadata = read_config(config_path)
    recipe = weight_files.quantization_file(metadata)
    if recipe:
        names.append(recipe)
    index = directory / weight_files.INDEX
    if index.exists():
        names.append(weight_files.INDEX)
        names.extend(weight_files.read_index(index))
    else:
        names.append("model.safetensors")
    before = {name: _identity(directory / name) for name in sorted(names)}
    if before["config.json"] != config_identity:
        raise ValueError("checkpoint config changed during resolution")
    inventory = tuple(
        weight_files.FileEntry(name, facts[2]) for name, facts in before.items()
    )
    header_digests = {}
    headers.read(directory, inventory, header_digests=header_digests)
    if known is not None:
        manifest = tuple(
            sorted(weight_files.files(known, local=True), key=lambda file: file.name)
        )
        if [f.name for f in manifest] != list(before):
            raise ValueError("local checkpoint files differ from the pinned manifest")
        if verify_checksums and any(
            isinstance(file, weight_files.LocalShard) for file in manifest
        ):
            raise ValueError("full verification requires a content-pinned manifest")
        _check_files(directory, manifest, before, header_digests, verify_payloads=False)
    elif verify_checksums:
        with phase(f"Resolve checkpoint fingerprints: {len(inventory)} files"):
            manifest = tuple(_checksum(directory, file) for file in inventory)
    else:
        manifest = tuple(
            weight_files.LocalShard(
                file.name, file.size, before[file.name][3], header_digests[file.name]
            )
            if file.name in header_digests
            else _checksum(directory, file)
            for file in inventory
        )
    if recipe:
        metadata[recipe] = read_config(directory / recipe)
    _check_unchanged(directory, before)
    return str(directory), metadata, manifest


def disk_bytes(manifest):
    # Only directory entries and links to verified external files, no payload copy.
    return (8 << 20) + sum(
        (len(PurePosixPath(file.name).parts) + 3) << 12 for file in manifest
    )


@contextmanager
def snapshot(reference, manifest, runtime):
    if runtime.disk_bytes < disk_bytes(manifest):
        raise ValueError("local checkpoint links exceed admitted initialization disk")
    with verified_directory(reference, manifest, runtime.cache_root) as directory:
        yield directory


@contextmanager
def verified_directory(reference, manifest, cache):
    """Pin the same local files for initialization and offline weight conversion."""
    source = Path(reference).resolve(strict=True)
    before = {file.name: _identity(source / file.name) for file in manifest}
    header_digests = {}
    headers.read(source, manifest, header_digests=header_digests)
    _check_files(source, manifest, before, header_digests, verify_payloads=True)
    _check_unchanged(source, before)
    with TemporaryDirectory(prefix="local-weights-", dir=cache) as root:
        directory = Path(root)
        for name in before:
            target = directory.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source / name)
        # Readers see exactly the manifest, even if the source contains unrelated
        # checkpoints. Source files must stay unchanged while initialization runs.
        yield directory
        # Compare the original paths again to catch writes and replaced links.
        # Strict pins also recheck a just-written file within one timestamp tick.
        _check_unchanged(source, before)
        for file in manifest:
            if isinstance(file, weight_files.WeightFile) and not settled_identity(
                before[file.name]
            ):
                try:
                    weight_files.verify(source / file.name, file)
                except ValueError as error:
                    raise ValueError(
                        "local checkpoint changed during initialization"
                    ) from error
