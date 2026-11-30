"""Atomic content-addressed on-disk cache for compiled ``BuiltTask`` bundles.

Each cache entry stores the serialized AOT executable payload together with its
verified lowering manifest and compiler memory facts in a single atomic file.
This avoids Inductor's ``AOTAutogradCache`` nonce misses (ordered effects /
``bypass_autograd_cache_key``) and ``FXGraphCache`` semantic-contract collisions
that otherwise force repeated cold recompiles inside ``TemporaryDirectory``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch._inductor import config
from torch._inductor.codecache import torch_key
from torch._inductor.runtime.cache_dir_utils import cache_dir

from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.toolchain import build_setup
from localmotion.task.manifest import ExecutableTaskManifest

from .inductor.manifest import toolchain

_MAGIC = b"LMTASK01"
_HEADER = struct.Struct(">8sI")
_CACHE_FORMAT_VERSION = 1


@lru_cache(maxsize=1)
def _compiler_source_digest() -> str:
    """Hash local compilation source files once per process."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _target_identity(inputs: Sequence[object]) -> Any:
    cuda_device: torch.device | None = None
    for value in inputs:
        if isinstance(value, torch.Tensor) and value.device.type == "cuda":
            cuda_device = value.device
            break
    if cuda_device is None:
        return "cpu"
    index = 0 if cuda_device.index is None else cuda_device.index
    return build_setup(torch.device("cuda", index))


def build_cache_dir() -> Path | None:
    """Return the persistent ``BuiltTask`` cache root, or ``None`` if disabled."""
    if os.environ.get("LOCALMOTION_DISABLE_BUILD_CACHE") == "1":
        return None
    explicit = os.environ.get("LOCALMOTION_BUILD_CACHE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    return Path(cache_dir()) / "localmotion_built_tasks"


def task_cache_key(
    artifact: GraphArtifact,
    *,
    build_version: int,
    inputs: Sequence[object],
    dependencies: Sequence[Mapping[str, str]],
    input_offsets: tuple[tuple[int, int], ...],
    numerical_contracts: tuple[str, ...],
) -> str:
    """Compute a strict content-addressed key for one compiled task."""
    payload = {
        "format": _CACHE_FORMAT_VERSION,
        "build_version": build_version,
        "compiler_source": _compiler_source_digest(),
        "artifact": artifact.compatibility_digest,
        "semantic_contract": artifact.storage_contract.compatibility_digest,
        "input_offsets": [list(pair) for pair in input_offsets],
        "numerical_contracts": list(numerical_contracts),
        "toolchain": toolchain(numerical_contracts),
        "torch_build": torch_key().hex(),
        "dependencies": [dict(item) for item in dependencies],
        "emulate_precision_casts": bool(config.emulate_precision_casts),
        "target": _target_identity(inputs),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _entry_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.lmtask"


def load_cached_task(
    key: str,
    *,
    artifact: GraphArtifact,
    numerical_contracts: tuple[str, ...],
) -> tuple[ExecutableTaskManifest, bytes, dict[str, Any]] | None:
    """Load and verify a single atomic cached ``BuiltTask`` entry."""
    root = build_cache_dir()
    if root is None:
        return None
    path = _entry_path(root, key)
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) < _HEADER.size:
        return None
    magic, meta_len = _HEADER.unpack_from(raw, 0)
    if magic != _MAGIC or len(raw) < _HEADER.size + meta_len:
        return None
    try:
        meta = json.loads(raw[_HEADER.size : _HEADER.size + meta_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict) or meta.get("key") != key:
        return None
    payload = raw[_HEADER.size + meta_len :]
    if len(payload) != meta.get("payload_len"):
        return None
    if hashlib.sha256(payload).hexdigest() != meta.get("payload_sha256"):
        return None
    manifest_dict = meta.get("manifest")
    memory = meta.get("memory")
    if not isinstance(manifest_dict, dict) or not isinstance(memory, dict):
        return None
    if (
        manifest_dict.get("semantic_contract_digest")
        != artifact.storage_contract.compatibility_digest
    ):
        return None
    try:
        manifest = ExecutableTaskManifest.from_dict(
            manifest_dict,
            semantic_contract=artifact.storage_contract,
            toolchain=toolchain(numerical_contracts),
        )
    except (KeyError, TypeError, ValueError):
        return None
    # Restore tuple type for off_device_output_leaves stored as JSON list.
    restored_memory = dict(memory)
    if isinstance(restored_memory.get("off_device_output_leaves"), list):
        restored_memory["off_device_output_leaves"] = tuple(
            restored_memory["off_device_output_leaves"]
        )
    return manifest, payload, restored_memory


def save_cached_task(
    key: str,
    *,
    manifest: ExecutableTaskManifest,
    payload: bytes,
    memory: Mapping[str, Any],
) -> None:
    """Atomically persist one compiled ``BuiltTask`` entry."""
    root = build_cache_dir()
    if root is None:
        return
    path = _entry_path(root, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    meta = {
        "format": _CACHE_FORMAT_VERSION,
        "key": key,
        "manifest": manifest.to_dict(),
        "memory": dict(memory),
        "payload_len": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = _HEADER.pack(_MAGIC, len(meta_bytes))
    tmp = path.parent / (
        f".tmp-{key[:12]}-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
    )
    try:
        with tmp.open("wb") as stream:
            stream.write(header)
            stream.write(meta_bytes)
            stream.write(payload)
        os.replace(tmp, path)
    except OSError:
        with suppress(OSError):
            tmp.unlink()
