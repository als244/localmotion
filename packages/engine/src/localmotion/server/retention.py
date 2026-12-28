"""Conservative generation removal while the owner is exclusively leased."""

from localmotion_client.protocol.checkpoints import (
    CHECKPOINT_MEDIA_TYPE,
    WEIGHTS_MEDIA_TYPE,
    CheckpointManifest,
    WeightsManifest,
)
from localmotion_client.protocol.requests import ArtifactRef

from .artifacts import MAX_GROUP_ARTIFACTS, ArtifactStore
from .startup.checkpoint import read_saved_manifest


def _load(
    store: ArtifactStore, reference: ArtifactRef
) -> CheckpointManifest | WeightsManifest:
    with store.open(reference) as stream:
        return read_saved_manifest(reference, stream)


def removal_set(store: ArtifactStore, ref: ArtifactRef) -> tuple[ArtifactRef, ...]:
    """Keep setup, shared ranks, conversion sources and frozen bases intact."""
    manifest = _load(store, ref)
    if len(manifest.ranks) + 1 > MAX_GROUP_ARTIFACTS:
        raise ValueError("too many files for an atomic removal")
    ranks = {row.archive.id: row.archive for row in manifest.ranks}
    for rank in ranks.values():
        if store.get(rank.id) != rank:
            raise ValueError("rank archive is missing or has changed")
    cursor = ""
    while page := store.page(after=cursor):
        for other in page:
            if other == ref or other.media_type not in (
                CHECKPOINT_MEDIA_TYPE,
                WEIGHTS_MEDIA_TYPE,
            ):
                continue
            saved = _load(store, other)
            info = saved.info
            used = {info.configuration.id, info.plans.id}
            if info.frozen_base is not None and info.frozen_base.artifact is not None:
                used.add(info.frozen_base.artifact.id)
            if info.conversion is not None:
                used.update(
                    (info.conversion.source.id, info.conversion.source_plans.id)
                )
            if ref.id in used:
                raise RuntimeError("generation is required by a retained export")
            for key in used:
                ranks.pop(key, None)
            for entry in saved.ranks:
                ranks.pop(entry.archive.id, None)
        cursor = page[-1].id
    return (ref, *ranks.values())
