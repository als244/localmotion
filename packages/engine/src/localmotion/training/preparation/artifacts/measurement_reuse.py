"""Bounded staging of compatible cases from a trusted measurement export."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from localmotion.artifacts._values import digest, encoded
from localmotion.artifacts.collection import MEASUREMENT_FORMAT, PhaseCollection
from localmotion.training.preparation.capture.templates import TemplateInventory
from localmotion_client._records import integer
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.training import ResolvedTraining

REUSE_NAME = "reused.json"
METADATA_BYTES = 16 << 20
_STAGES = ("programs", "measured", "calibrated", "communication")


def require_staged_reuse(root: Path, config: ResolvedTraining) -> None:
    """A reference alone cannot make a standalone phase silently ignore reuse."""
    if not config.preparation.reuse:
        return
    path = root / REUSE_NAME
    if not path.is_file() or path.stat().st_size > METADATA_BYTES:
        raise ValueError("preparation reuse must be staged by service storage first")
    value = json.loads(path.read_bytes())
    if (
        type(value.get("version")) is not int
        or value["version"] != 1
        or value.get("configuration") != digest(config.to_dict())
    ):
        raise ValueError("staged reuse belongs to another preparation configuration")


def stage_measurements(
    source: BinaryIO,
    reference: ArtifactRef,
    root: Path,
    inventory: TemplateInventory,
    *,
    context: Mapping[str, Any],
    max_disk_bytes: int,
    max_files: int,
) -> Mapping[str, Any]:
    """Copy original compatible files; phase workers still validate their target.

    The service must authenticate a completed preparation record before passing
    this stream. An uploaded archive is not sufficient provenance. Build/measure
    reuse follows exact capture identities and measurement controls. Calibration
    additionally requires the same complete inventory and physical assignment.
    The caller owns a fresh directory containing only its new preparation job,
    and the whole host/disk envelope through cleanup.
    """
    integer(max_disk_bytes, "reuse disk bytes", minimum=1)
    integer(max_files, "reuse file count", minimum=1)
    checksum = hashlib.sha256()
    size = 0
    while block := source.read(64 << 10):
        size += len(block)
        if size > reference.size_bytes:
            raise ValueError("measurement export exceeds its immutable reference")
        checksum.update(block)
    if size != reference.size_bytes or checksum.hexdigest() != reference.sha256:
        raise ValueError("measurement export failed its content checksum")
    source.seek(0)
    with zipfile.ZipFile(source) as archive:
        files = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=max_files)
        selected, calibration = _select(files, inventory, context)
        requested = inventory.layouts.setup.config
        descriptions = {dest: files.files[src] for dest, src in selected.items()}
        receipt = {
            "version": 1,
            "configuration": digest(requested.to_dict()),
            "source": reference.to_dict(),
            "files": descriptions,
            "calibration_reused": calibration,
        }
        body = encoded(receipt)
        if len(body) > METADATA_BYTES:
            raise ValueError("reuse manifest exceeds its metadata bound")
        existing = tuple(root.iterdir())
        if any(
            path.name not in {"preparation.lm", ".preparation.lock"}
            or not path.is_file()
            or path.is_symlink()
            for path in existing
        ):
            raise ValueError("reuse requires a fresh owned preparation directory")
        directories = {Path(name).parent for name in selected}
        count = len(existing) + len(selected) + len(directories) + 1
        used = 4096 * count + sum(path.stat().st_size for path in existing)
        used += len(body) + sum(row["size_bytes"] for row in descriptions.values())
        if count > max_files or used > max_disk_bytes:
            raise ValueError(
                "measurement reuse exceeds the preparation storage envelope"
            )
        for name, member in selected.items():
            target = root / name
            target.parent.mkdir(exist_ok=True)
            with files.open(member) as stream, target.open("xb") as destination:
                files.verify(member, stream, destination)
        # This completion marker is written only after every selected file agrees.
        with (root / REUSE_NAME).open("xb") as destination:
            destination.write(body)
    return receipt


def _select(
    files: PhaseCollection,
    inventory: TemplateInventory,
    context: Mapping[str, Any],
) -> tuple[dict[str, str], bool]:
    manifest = files.manifest
    original = ResolvedTraining.from_dict(manifest["configuration"])
    descriptions, captures = manifest["files"], manifest["captures"]
    if not isinstance(descriptions, dict) or not isinstance(captures, dict):
        raise ValueError("measurement export requires file/capture inventories")
    for key in captures:
        if not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise ValueError("measurement export has an invalid capture identity")
    requested = inventory.layouts.setup.config
    common = inventory.templates.keys() & captures.keys()
    if not common:
        raise ValueError("measurement export has no compatible requested captures")
    measurements = (
        original.preparation.measurement == requested.preparation.measurement
        and original.preparation.external_headroom_bytes
        == requested.preparation.external_headroom_bytes
    )
    # Older collections stored measured Programs under the stage name "profiled".
    # Validate the original path before staging the bytes under their current name.
    by_capture: dict[str, dict[str, str]] = {}
    for key in common:
        stages = {}
        for original_stage, path in captures[key]["files"].items():
            stage = "measured" if original_stage == "profiled" else original_stage
            if stage not in _STAGES:
                continue
            if (
                stage in stages
                or path != f"{original_stage}/{key}.lm"
                or path not in descriptions
            ):
                raise ValueError(
                    "measurement file is outside its declared capture or duplicated"
                )
            stages[stage] = path
        by_capture[key] = stages
    calibration = (
        measurements
        and inventory.templates.keys() == captures.keys()
        and dict(context) == manifest.get("context")
        and all(set(_STAGES) <= stages.keys() for stages in by_capture.values())
    )
    reusable = _STAGES if calibration else _STAGES[:2] if measurements else _STAGES[:1]
    selected = {}
    for key in sorted(common):
        for stage in reusable:
            path = by_capture[key].get(stage)
            if path is None:
                # Retry failed cases; retain their old diagnostics in the source.
                continue
            selected[f"{stage}/{key}.lm"] = path
    if not selected:
        raise ValueError("measurement export has no completed compatible files")
    return selected, calibration
