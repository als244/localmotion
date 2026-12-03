"""Persist collector evidence with the existing artifact journal and aliases."""

import hashlib
from dataclasses import replace

from localmotion.orchestration.capture.files import CaptureHandle
from localmotion.orchestration.launch.publication import OutputSpec, OutputWriter
from localmotion_client.protocol.captures import (
    WINDOW_BYTES,
    ProfilerManifest,
    ProfilerWindow,
    rank_name,
)
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.service import CONTROL_MEDIA_TYPE

from .artifacts import ArtifactStore
from .records.artifact_index import PROFILER_ALIAS, ArtifactAlias
from .records.requests import RunIdentity


def read_manifest(
    store: ArtifactStore, identity: RunIdentity, rank: int
) -> ProfilerManifest | None:
    if store.owner_id != identity.owner_id:
        raise PermissionError("capture lookup crossed owner scope")
    reference = store.resolve_alias(
        identity.session_id, identity.run_id, rank_name(rank), kind=PROFILER_ALIAS
    )
    if reference is None:
        return None
    if (
        reference.size_bytes > WINDOW_BYTES
        or reference.media_type != CONTROL_MEDIA_TYPE
    ):
        raise ValueError("capture manifest exceeds its metadata envelope")
    with store.open(reference) as stream:
        raw = stream.read(WINDOW_BYTES + 1)
    if hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise ValueError("capture manifest failed its checksum")
    value = decode(raw, max_bytes=WINDOW_BYTES)
    if not isinstance(value, ProfilerManifest) or (
        value.session_id,
        value.run_id,
        value.rank,
    ) != (identity.session_id, identity.run_id, rank):
        raise ValueError("capture manifest differs from its run or rank")
    if store.get(value.plans.id) != value.plans or (
        value.report is not None and store.get(value.report.id) != value.report
    ):
        raise ValueError("capture manifest refers to unpublished artifacts")
    return value


def publish_manifest(store: ArtifactStore, value: ProfilerManifest) -> None:
    raw = encode(value, max_bytes=WINDOW_BYTES)
    digest = hashlib.sha256(raw).hexdigest()
    reference = ArtifactRef(
        "profiler-manifest." + digest, digest, len(raw), CONTROL_MEDIA_TYPE
    )
    alias = ArtifactAlias(
        value.session_id,
        value.run_id,
        rank_name(value.rank),
        reference.id,
        PROFILER_ALIAS,
    )
    existing = store.get(reference.id)
    if existing is not None:
        if existing != reference:
            raise ValueError("capture manifest ID names different content")
        store.name(reference, alias)
        return

    def write(_: OutputSpec, writer: OutputWriter) -> ArtifactRef:
        part = memoryview(raw)
        while part:
            part = part[writer.write(part) :]
        return reference

    # Publish the immutable record and current-name update in one durable commit.
    store.produce_group(
        (OutputSpec(reference.id, len(raw), reference.media_type),), write, alias=alias
    )


def missing_manifest(value: ProfilerManifest, error: str) -> ProfilerManifest:
    return replace(
        value,
        status="missing",
        report=None,
        error=error,
        window=ProfilerWindow(
            value.window.start_step, value.window.num_steps, "missing", error=error
        ),
    )


def finalize_manifest(
    store: ArtifactStore, value: ProfilerManifest, capture: CaptureHandle | None
) -> None:
    if capture is None:
        result = missing_manifest(value, "Collector did not reach worker launch.")
    else:
        outcome = capture.outcome()  # Requires confirmed producer exit.
        result = replace(
            value,
            window=outcome.window,
            status=outcome.status,
            report=outcome.report,
            error=outcome.error,
        )
        if result.report is not None:
            try:
                store.put(result.report, capture.open)
            except Exception as error:
                # Capture delivery cannot replay or invalidate completed training.
                # If the journal is uncertain, publishing the failure below also
                # fails and retains owners for explicit reconciliation.
                message = (str(error).strip() or type(error).__name__)[:1024].rstrip()
                result = replace(result, status="failed", report=None, error=message)
    publish_manifest(store, result)
