"""Authenticate measured-run provenance before staging preparation artifacts."""

import hashlib
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from localmotion.artifacts.collection import PhaseCollection, variant_collection
from localmotion.server.artifacts import ArtifactStore
from localmotion.server.records.requests import RunIdentity
from localmotion.server.records.runs import RunCatalog
from localmotion.training.preparation.artifacts.measurement_reuse import (
    stage_measurements,
)
from localmotion.training.preparation.phases.job import (
    JOB_NAME,
    PreparationJob,
)
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.training import ResolvedTraining


def _verify_build(path: Path, build: ArtifactRef, max_disk_bytes: int) -> None:
    if build.size_bytes > max_disk_bytes:
        raise ValueError("build artifact exceeds the preparation disk envelope")
    with path.open("rb") as reader:
        if hashlib.file_digest(reader, "sha256").hexdigest() != build.sha256:
            raise ValueError("build artifact failed its content checksum")


@contextmanager
def grouped_build(
    artifacts: ArtifactStore, build: ArtifactRef | None, *, max_disk_bytes: int
) -> Iterator[PhaseCollection | None]:
    if build is None:
        yield None
        return
    with artifacts.local_path(build) as path, zipfile.ZipFile(path) as archive:
        group = variant_collection(archive, "build")
        if group is not None:
            _verify_build(path, build, max_disk_bytes)
        yield group


def stage_preparation_reuse(
    artifacts: ArtifactStore,
    catalog: RunCatalog,
    config: ResolvedTraining,
    root: Path,
    *,
    packages: Sequence[str],
    context: Mapping[str, Any],
    max_disk_bytes: int,
    max_files: int,
    host_limit_bytes: int | None = None,
    prebuilt_directory: Path | None = None,
    build: ArtifactRef | None = None,
) -> Mapping[str, Any] | None:
    """Stage an operator's prebuild or this authenticated owner's measurements."""
    reuse = config.preparation.reuse
    if build is not None and reuse:
        raise ValueError(
            "profiling a build and reusing a measurement are separate inputs"
        )
    if not reuse:
        source_path = (
            nullcontext(prebuilt_directory)
            if build is None
            else artifacts.local_path(build)
        )
        with source_path as path:
            if path is None:
                return None
            from localmotion.training.preparation.prebuilt import stage_prebuilt

            if build is not None:
                _verify_build(path, build, max_disk_bytes)
            stage_prebuilt(
                path,
                root,
                PreparationJob(tuple(packages), config, host_limit_bytes),
                max_disk_bytes=max_disk_bytes,
                max_files=max_files,
            )
        return None
    source = reuse.get("measurements")
    if (
        set(reuse) != {"measurements"}
        or not isinstance(source, Mapping)
        or set(source) != {"session_id", "run_id"}
        or any(not isinstance(source[key], str) for key in source)
    ):
        raise ValueError("reuse requires a measured preparation session_id and run_id")
    # Values are validated again by RunIdentity; no owner can be supplied here.
    identity = RunIdentity(
        artifacts.owner_id, str(source["session_id"]), str(source["run_id"])
    )
    info = catalog.get(identity)
    if info is None or info.state != "prepared" or info.preparation_export is None:
        raise ValueError(
            "reuse source is not a completed preparation owned by this caller"
        )
    requested = PreparationJob(tuple(packages), config, host_limit_bytes)
    _, inventory = requested.resolve()
    # Never turn an uploaded ZIP into executable evidence by accepting its label.
    # The durable run record pins this exact server-produced export.
    with artifacts.open(info.preparation_export) as stream:
        root.mkdir()
        requested.save(root / JOB_NAME)
        return stage_measurements(
            stream,
            info.preparation_export,
            root,
            inventory,
            context=context,
            max_disk_bytes=max_disk_bytes,
            max_files=max_files,
        )
