"""Bounded artifact downloads and resumable uploads within one owner scope."""

from __future__ import annotations

import hashlib
import re
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from localmotion.artifacts.collection import PhaseCollection, variant_collection
from localmotion.orchestration.launch.admission import ResourcesUnavailable
from localmotion.orchestration.nodes.selection import HardwareSelectionError
from localmotion.server.artifacts import ArtifactStore
from localmotion.server.startup.checkpoint import (
    read_saved_manifest,
    require_checkpoint_dependencies,
)
from localmotion.training.preparation.artifacts.bundle import read_saved_plan_config
from localmotion_client import Model
from localmotion_client._records import number
from localmotion_client.protocol.checkpoints import (
    CHECKPOINT_MEDIA_TYPE,
    WEIGHTS_MEDIA_TYPE,
)
from localmotion_client.protocol.codec import (
    MAX_METADATA_BYTES,
    ProtocolError,
    decode,
)
from localmotion_client.protocol.creation import PlanSelection
from localmotion_client.protocol.plans import PlanSummaryPage, summary_id
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.service import (
    CONTROL_MEDIA_TYPE,
    ServiceError,
)
from localmotion_client.protocol.training import ResolvedTraining
from localmotion_client.protocol.uploads import ArtifactUpload

if TYPE_CHECKING:
    from ..http import _Body, _Handler


_CHUNK = 64 << 10


def download(exchange: _Handler, owner: str, name: str) -> None:
    with exchange.server.artifacts(owner) as store:
        if store.owner_id != owner:
            raise PermissionError("artifact lookup crossed owner scope")
        reference = store.get(name)
        if reference is None:
            raise KeyError(name)
        ranges = exchange.headers.get_all("Range") or []
        offset = 0
        if ranges:
            if (
                len(ranges) != 1
                or re.fullmatch(r"bytes=(?:0|[1-9][0-9]{0,18})-", ranges[0]) is None
            ):
                raise ProtocolError("artifact range requires one start offset")
            offset = int(ranges[0][6:-1])
        matches = exchange.headers.get_all("If-Match") or []
        if (ranges or matches) and matches != ['"' + reference.sha256 + '"']:
            exchange._reply(
                ServiceError(
                    "artifact_changed",
                    "Range requires the exact artifact checksum.",
                ),
                412,
            )
            return
        if ranges and offset >= reference.size_bytes:
            exchange._reply(
                ServiceError(
                    "invalid_range",
                    "Artifact range starts outside its content.",
                ),
                416,
                content_range=f"bytes */{reference.size_bytes}",
            )
            return
        with store.open(reference) as stream:
            stream.seek(offset)
            exchange._headers(
                206 if ranges else 200,
                reference.size_bytes - offset,
                reference.media_type,
                etag=reference.sha256,
                content_range=(
                    f"bytes {offset}-{reference.size_bytes - 1}/{reference.size_bytes}"
                    if ranges
                    else None
                ),
            )
            remaining = reference.size_bytes - offset
            while remaining:
                exchange.progressed()
                block = stream.read(min(_CHUNK, remaining))
                if not block:
                    raise OSError("stored artifact became truncated")
                exchange.wfile.write(block)
                remaining -= len(block)
    return


def build_config(exchange: _Handler, owner: str, name: str) -> None:
    """Return the workload embedded in this owner's uploaded build."""
    from localmotion.training.preparation.prebuilt import read_build_config

    with exchange.server.artifacts(owner) as store:
        if store.owner_id != owner:
            raise PermissionError("artifact lookup crossed owner scope")
        reference = store.get(name)
        if reference is None:
            raise KeyError(name)
        with store.local_path(reference) as path:
            try:
                config = read_build_config(path)
            except (zipfile.BadZipFile, ValueError, KeyError) as error:
                raise ProtocolError(str(error)) from error
        exchange._reply(config)


PlanPlacementCheck = Callable[
    [Mapping[str, Any], PlanSelection, ArtifactStore, Callable[[], Model]], None
]


def select_member(
    store: ArtifactStore,
    group: PhaseCollection,
    request: PlanSelection,
    check: PlanPlacementCheck,
) -> ArtifactRef:
    rows = group.manifest["variants"]
    if request.name is not None:
        rows = [row for row in rows if row["name"] == request.name]
        if not rows:
            raise ValueError(f"unknown saved plan {request.name!r}")
    else:
        rows = sorted(
            (
                r
                for r in rows
                if r["alternative"] is False
                and r["scenario"] == "measured"
                and r["estimated_step_seconds"] is not None
            ),
            key=lambda r: (
                number(r["estimated_step_seconds"], "estimated duration", minimum=0),
                r["name"],
            ),
        )
    failures = []
    for row in rows:
        member = row["file"]

        def model_from_bundle(file: str = member) -> Model:
            with group.open(file) as stream:
                return read_saved_plan_config(stream).model

        try:
            check(row, request, store, model_from_bundle)
        except (HardwareSelectionError, ResourcesUnavailable) as error:
            failures.append(f"{row['name']}: {error}")
            continue
        break
    else:
        detail = "; ".join(failures) or (
            "select a custom communication scenario or alternative with plan_name"
        )
        raise ValueError(f"no eligible saved plan fits this allocation: {detail}")
    info = group.files[member]
    reference = ArtifactRef(
        "plan." + info["sha256"], info["sha256"], info["size_bytes"]
    )
    return store.put(reference, lambda _: group.open(member))


def select_plan(
    exchange: _Handler, owner: str, name: str, request: PlanSelection
) -> None:
    with exchange.server.artifacts(owner) as store:
        if store.owner_id != owner:
            raise PermissionError("plan selection crossed owner scope")
        reference = store.get(name)
        if reference is None:
            raise KeyError(name)
        try:
            with store.open(reference) as stream, zipfile.ZipFile(stream) as archive:
                group = variant_collection(archive, "plans")
                if group is not None:
                    if exchange.server.check_plan_placement is None:
                        raise ValueError(
                            "plan selection requires a configured training allocation"
                        )
                    reference = select_member(
                        store, group, request, exchange.server.check_plan_placement
                    )
                elif request.name not in (None, "default"):
                    raise ValueError(
                        f"unknown saved plan {request.name!r} in single-plan bundle"
                    )
        except (zipfile.BadZipFile, ValueError) as error:
            raise ProtocolError(str(error)) from error
        exchange._reply(reference)


def plan_config(exchange: _Handler, owner: str, name: str) -> None:
    """Read ``ResolvedTraining`` saved inside a Plans bundle or its summary."""
    with exchange.server.artifacts(owner) as store:
        if store.owner_id != owner:
            raise PermissionError("artifact lookup crossed owner scope")
        reference = store.get(name)
        if reference is None:
            raise KeyError(name)
        summary_ref = store.get(summary_id(reference, 0))
        if (
            summary_ref is not None
            and summary_ref.media_type == CONTROL_MEDIA_TYPE
            and summary_ref.size_bytes <= MAX_METADATA_BYTES
        ):
            with store.open(summary_ref) as stream:
                raw = stream.read(MAX_METADATA_BYTES + 1)
            page = decode(raw, max_bytes=MAX_METADATA_BYTES)
            if isinstance(page, PlanSummaryPage) and page.plans == reference:
                cfg_ref = store.get("configuration." + page.configuration_sha256)
                if (
                    cfg_ref is not None
                    and cfg_ref.media_type == CONTROL_MEDIA_TYPE
                    and cfg_ref.size_bytes <= MAX_METADATA_BYTES
                ):
                    with store.open(cfg_ref) as stream:
                        cfg_raw = stream.read(MAX_METADATA_BYTES + 1)
                    if hashlib.sha256(cfg_raw).hexdigest() == cfg_ref.sha256:
                        resolved = decode(cfg_raw, max_bytes=MAX_METADATA_BYTES)
                        if isinstance(resolved, ResolvedTraining):
                            exchange._reply(resolved)
                            return
        try:
            with store.open(reference) as stream:
                resolved = read_saved_plan_config(stream)
        except (zipfile.BadZipFile, ValueError) as error:
            raise ProtocolError(str(error)) from error
        exchange._reply(resolved)


def uploads(
    exchange: _Handler, owner: str, parts: tuple[str, ...], body: _Body
) -> None:
    """Authenticated artifact registration; never creates or mutates a run."""
    with exchange.server.artifacts(owner) as store:
        if store.owner_id != owner:
            raise PermissionError("upload crossed artifact owner scope")
        if not parts and exchange.command == "POST":
            if exchange.headers.get("Content-Type") != CONTROL_MEDIA_TYPE:
                raise ProtocolError("upload requires control metadata")
            request = body.record()
            if type(request) is not ArtifactUpload:
                raise ProtocolError("upload requires an immutable artifact reference")
            exchange._reply(store.uploads.begin(request.reference))
            return
        if not parts:
            raise KeyError("unknown upload route")
        name = parts[0]
        status = store.uploads.get(name)
        if status is None:
            raise KeyError("unknown upload")
        if len(parts) == 1 and exchange.command == "GET":
            exchange._reply(status)
            return
        if len(parts) == 4 and parts[1] == "chunks" and exchange.command == "PUT":
            if (
                re.fullmatch(r"0|[1-9][0-9]{0,18}", parts[2]) is None
                or exchange.headers.get("Content-Type") != status.reference.media_type
            ):
                raise ProtocolError("invalid upload chunk offset or media type")
            exchange._reply(
                store.uploads.chunk(name, int(parts[2]), body.length, parts[3], body)
            )
            return
        if body.length:
            raise ProtocolError("upload action has an unexpected body")
        if len(parts) == 2 and parts[1] == "complete" and exchange.command == "POST":

            def validate(path: Path) -> None:
                if status.reference.media_type in (
                    CHECKPOINT_MEDIA_TYPE,
                    WEIGHTS_MEDIA_TYPE,
                ):
                    with path.open("rb") as stream:
                        manifest = read_saved_manifest(status.reference, stream)
                    # Older directories contain only ranks. Initialization
                    # and resume check setup dependencies before startup.
                    require_checkpoint_dependencies(store, manifest, setup=False)

            exchange._reply(store.uploads.complete(name, validate=validate))
            return
        if len(parts) == 1 and exchange.command == "DELETE":
            store.uploads.abort(name)
            exchange._reply(ArtifactUpload(status.reference))
            return
        raise KeyError("unknown upload route")


def retention(exchange: _Handler, owner: str, name: str, reference: object) -> None:
    from localmotion_client.protocol.checkpoints import RemovalReceipt

    if not isinstance(reference, ArtifactRef) or reference.id != name:
        raise ProtocolError("expected the exact generation reference")
    maintenance = exchange.server.maintain_artifacts
    if maintenance is None:
        raise KeyError("artifact maintenance is unavailable")
    dry_run = exchange.command == "POST"
    try:
        with maintenance(owner) as store:
            if store.owner_id != owner:
                raise PermissionError("generation removal crossed owner scope")
            size = store.remove_generation(reference, dry_run=dry_run)
    except RuntimeError:
        exchange._reply(
            ServiceError(
                "generation_busy",
                "Close active runs and transfers first. "
                "Retained exports may depend on these weights.",
            ),
            409,
        )
        return
    exchange._reply(RemovalReceipt(reference, size, dry_run))
