"""Resolve initial model values, weights and checkpoint dependencies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from localmotion.server.artifacts import ArtifactStore
from localmotion.server.startup.checkpoint import (
    CheckpointResolver,
    read_saved_manifest,
)
from localmotion.server.startup.weights import ResolvedWeights, resolve_weights
from localmotion.training.components import InitializationContext, load_registry
from localmotion.training.preparation.setup import ResolvedSetup
from localmotion.training.session.checkpoint import ResolvedCheckpoint
from localmotion.training.worker.initialization import (
    initialization_staging,
    prepare_frozen_initialization,
    prepare_initialization,
    restore_staging,
)
from localmotion_client import Model, Parallelism
from localmotion_client.protocol.checkpoints import WEIGHTS_MEDIA_TYPE
from localmotion_client.protocol.creation import PlanSelection, TrainingCreation
from localmotion_client.protocol.requests import ArtifactRef


def resolve_initialization(
    artifacts: ArtifactStore,
    session_id: str,
    creation: TrainingCreation,
    setup: ResolvedSetup,
) -> tuple[ResolvedCheckpoint | None, ResolvedWeights | None, list[ArtifactRef]]:
    """Resolve saved values and only the model initializers they still need."""
    execution = creation.config.execution
    checkpoint = (
        None
        if creation.checkpoint is None
        else CheckpointResolver(
            artifacts,
            session_id=session_id,
            world_size=None,
            configuration=setup.initialization_config,
        ).resolve(creation.checkpoint)
    )
    weights = []
    weights_source = None
    initial = creation.config.model.initialize
    if (
        checkpoint is None
        and creation.kind == "training"
        and initial is not None
        and initial.kind == "artifact"
    ):
        assert initial.reference is not None
        ref = artifacts.get(initial.reference)
        if ref is None:
            raise ValueError("initial weights are not in this owner's artifact storage")
        if ref.media_type == WEIGHTS_MEDIA_TYPE:
            weights_source = resolve_weights(
                artifacts, ref, setup.initialization_config
            )
        else:
            weights.append(ref)
    saved = checkpoint if checkpoint is not None else weights_source
    # Complete saved state supplies all model values. Only declared
    # frozen omissions need an installed base initializer and its source.
    if saved is None and creation.kind == "training":
        prepare_initialization(setup)
    elif saved is not None:
        base = saved.manifest.info.frozen_base
        if base is not None:
            for rank in range(setup.context.parallelism.world_size):
                initial_base = prepare_frozen_initialization(setup, base, rank)
                restore_staging(initial_base, execution.max_staging_bytes)
        if base is not None and base.artifact is not None:
            weights.append(base.artifact)
    return checkpoint, weights_source, weights


def plan_initialization_staging(
    packages: Sequence[str],
    artifacts: ArtifactStore,
    model_from_bundle: Callable[[], Model],
    layout: Parallelism,
    shapes: Mapping[str, Any],
    request: PlanSelection,
    capacity: int,
) -> tuple[int, ...]:
    """Read the selected initializer's declared CPU bounds without opening weights."""
    model = model_from_bundle()
    if request.initialize is not None:
        model = replace(model, initialize=request.initialize)
    source = model.initialize
    saved = request.checkpoint
    if saved is not None and artifacts.get(saved.id) != saved:
        raise ValueError("checkpoint is unavailable in this owner's artifact storage")
    if saved is None and source is not None and source.kind == "artifact":
        assert source.reference is not None
        weights = artifacts.get(source.reference)
        if weights is not None and weights.media_type == WEIGHTS_MEDIA_TYPE:
            saved = weights
    needs_base = shapes["omits_frozen"]
    generation = saved is not None and saved.media_type == WEIGHTS_MEDIA_TYPE
    if saved is not None:
        with artifacts.open(saved) as stream:
            base = read_saved_manifest(saved, stream).info.frozen_base
        needs_base = base is not None
        if base is not None:
            model, source = base.model, base.model.initialize
    if saved is not None and not generation and not needs_base:
        size = initialization_staging(None, capacity, saved=True, restore=False)
        return (size,) * layout.world_size

    assert model.name is not None
    resolved = load_registry(packages).resolve_model(model.name, settings=model)
    peaks = []
    for rank in range(layout.world_size):
        temporary = (
            tuple(shapes["temporary"][str(rank)])
            if generation and not needs_base
            else None
        )
        description = None
        if temporary != ():
            if source is None:
                raise ValueError(
                    "worker creation requires explicit weights or a checkpoint"
                )
            context = InitializationContext(model, source, layout, rank, temporary)
            description = resolved.describe_initialization(context)
        peaks.append(
            initialization_staging(
                description,
                capacity,
                saved=saved is not None,
                restore=needs_base or generation,
            )
        )
    return tuple(peaks)
