"""Remote creation/reattachment; no build, planner or worker implementation here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ._async import RunFuture
from ._progress import ProgressDisplay
from ._records import record
from .artifacts import ArtifactHandle
from .checkpoints import CheckpointHandle
from .config import Execution, Memory, Resources
from .protocol.codec import MAX_METADATA_BYTES, decode, encode
from .protocol.creation import PlanSelection, TrainingCreation
from .protocol.preparation import ResolvedPreparation
from .protocol.preview import TrainingDescription
from .protocol.requests import ArtifactRef, WriterLease, identifier
from .protocol.runs import RunInfo
from .protocol.setup import TrainingSetup
from .protocol.training import ResolvedTraining
from .training import TrainingClient

if TYPE_CHECKING:
    from .service import ServiceClient


class CreationError(RuntimeError):
    """A run or job that failed, stopped or closed before it was ready.

    Raised by the futures of `ServiceClient.create_training_client`,
    `ServiceClient.prepare_training`, `ServiceClient.plan_training` and
    their reattaching counterparts. The service keeps the run's record and
    logs.

    Parameters
    ----------
    info : RunInfo
        The run's record as last read, with its ``state`` and ``error``.
    """

    def __init__(self, info: RunInfo) -> None:
        self.info = info
        super().__init__(f"training run {info.run_id} is {info.state}: {info.error}")


def _info(service: ServiceClient, value: object, run_id: str) -> RunInfo:
    if not isinstance(value, RunInfo) or (
        value.owner_id != service.info.owner_id
        or value.session_id != service.session_id
        or value.run_id != run_id
    ):
        raise ValueError("creation lookup crossed authenticated run scope")
    return value


def _ready(
    service: ServiceClient, run_id: str, *, read_only: bool, progress: ProgressDisplay
) -> RunInfo:
    route = f"/v1/runs/{service.session_id}/{run_id}"
    while True:
        service._work.check()
        reply = service._transport.request("GET", route)
        info = _info(service, reply.value, run_id)
        if info.kind != "training":
            raise ValueError("preparation jobs have no training client")
        final = (
            read_only
            or info.state in ("failed", "closed", "stopped")
            or (reply.status == 200 and info.state != "preparing")
        )
        progress.update(service, info, final=final)
        if read_only or (reply.status == 200 and info.state == "ready"):
            return info
        if info.state in ("failed", "closed", "stopped"):
            raise CreationError(info)
        service._work.pause()


def _attach(service: ServiceClient, info: RunInfo) -> WriterLease:
    writer_id = uuid4().hex
    route = f"/v1/runs/{info.session_id}/{info.run_id}/writers/{writer_id}"
    while True:
        service._work.check()
        reply = service._transport.request("POST", route)
        writer = reply.value
        if not isinstance(writer, WriterLease) or (
            writer.run_id != info.run_id
            or writer.writer_id != writer_id
            or writer.server_incarnation != service.info.server_incarnation
        ):
            raise ValueError("writer attachment returned a different identity")
        if reply.status == 200:
            return writer
        if reply.status != 202:
            raise ValueError("unknown writer attachment progress")
        # A confirmed 202 continues this exact attachment. An exchange failure
        # propagates; it does not retry or acquire a replacement writer silently.
        service._work.pause()


def _config(service: ServiceClient, reference: ArtifactRef) -> ResolvedTraining:
    if reference.size_bytes > MAX_METADATA_BYTES:
        raise ValueError("saved configuration exceeds its control metadata bound")
    with BytesIO() as stream:
        service._transport.download("/v1/artifacts/" + reference.id, reference, stream)
        value = decode(stream.getvalue())
    if not isinstance(value, ResolvedTraining):
        raise ValueError("run artifact is not a resolved configuration")
    return value


def get_training_client(
    service: ServiceClient,
    run_id: str,
    *,
    read_only: bool = False,
    progress: bool = False,
) -> RunFuture[TrainingClient]:
    identifier(run_id, "run ID")
    if type(read_only) is not bool:
        raise TypeError("read_only must be boolean")
    display = ProgressDisplay(progress)
    future: RunFuture[TrainingClient] = RunFuture(service.session_id, run_id)

    def attach() -> TrainingClient:
        info = _ready(service, run_id, read_only=read_only, progress=display)
        config = _config(service, info.configuration)
        writer = None if read_only else _attach(service, info)
        return TrainingClient(service, info, config, writer)

    service._work.submit(attach, future=future)
    return future


def _automatic(memory: Memory) -> bool:
    """Whether a budget is automatic (zero), sized only when the run is described."""
    return memory.device_gib == 0 or memory.spill_gib == 0


def _plans_config(service: ServiceClient, plans: ArtifactRef) -> ResolvedTraining:
    return service._request("GET", f"/v1/artifacts/{plans.id}/config", ResolvedTraining)


def _relocate_checkpoint(config: ResolvedTraining, path: str) -> ResolvedTraining:
    """Keep the original revision and manifest for verification on the server."""
    weights = config.model.initialize
    if (
        weights is None
        or weights.kind != "pretrained"
        or not weights.reference
        or not PurePosixPath(weights.reference).is_absolute()
    ):
        raise ValueError("checkpoint_path requires Plans with local pretrained weights")
    model = replace(config.model, initialize=replace(weights, reference=path))
    return replace(config, model=model)


def _with_capture_sources(
    requested: ResolvedTraining, captured: ResolvedTraining
) -> ResolvedTraining:
    """Register the supplied settings with the provenance of the embedded Programs."""

    def preparation(value: ResolvedPreparation) -> ResolvedPreparation:
        if value.preset == captured.preparation.preset:
            return replace(value, source=captured.preparation.source)
        return value

    return replace(
        requested,
        engine_source=captured.engine_source,
        client_source=captured.client_source,
        component_sources={
            name: captured.component_sources.get(name, source)
            if name != "reference"
            else source
            for name, source in requested.component_sources.items()
        },
        policy_sources={
            name: captured.policy_sources.get(name, source)
            for name, source in requested.policy_sources.items()
        },
        preparation=preparation(requested.preparation),
        workers=[
            worker
            if worker.preparation is None
            else replace(worker, preparation=preparation(worker.preparation))
            for worker in requested.workers
        ],
    )


def _resume_config(
    service: ServiceClient, plans: ArtifactRef, checkpoint: ArtifactRef
) -> ResolvedTraining:
    manifest = CheckpointHandle(checkpoint, service)._manifest()[0]
    if manifest.info.plans.same_content(plans):
        # A copied native checkpoint already pins its exact resolved settings.
        # It need not carry a generated summary/cache page from the old server.
        reference = manifest.info.configuration
        del manifest
        return _config(service, reference)
    del manifest
    # Changed ownership uses the target Plans' settings, not the source layout.
    return _plans_config(service, plans)


def create_training_client(
    service: ServiceClient,
    *,
    config: TrainingSetup | ResolvedTraining | None = None,
    plans: ArtifactRef | ArtifactHandle | str | Path | None = None,
    plan_name: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint: ArtifactRef | ArtifactHandle | None = None,
    wait_for_resources: bool = False,
    name: str | None = None,
    labels: Mapping[str, str] | None = None,
    progress: bool = False,
    resources: Resources | None = None,
    worker_resources: Sequence[Resources | None] | None = None,
    **setup: Any,
) -> RunFuture[TrainingClient]:
    display = ProgressDisplay(progress)
    source = plans.reference if isinstance(plans, ArtifactHandle) else plans
    if isinstance(source, (str, Path)):
        source = Path(source).absolute()
    if plan_name is not None and source is None:
        raise ValueError("plan_name requires saved plans")
    checkpoint_ref = (
        checkpoint.reference if isinstance(checkpoint, ArtifactHandle) else checkpoint
    )
    # Freeze organization/control settings before the asynchronous description.
    from .protocol.runs import organization

    frozen_labels = organization(name, {} if labels is None else labels)
    resource_request = (
        None if resources is None else record(Resources, resources, "resources")
    )
    if type(wait_for_resources) is not bool:
        raise TypeError("wait_for_resources must be boolean")
    for value in (None if isinstance(source, Path) else source, checkpoint_ref):
        if value is not None and not isinstance(value, ArtifactRef):
            raise TypeError("saved Plans/checkpoint require server artifact references")
    portable, extracted_workers = service._split_workers(setup, worker_resources)
    if checkpoint_path is not None:
        if source is None or config is not None or set(portable) - {"execution"}:
            raise ValueError("checkpoint_path requires saved plans without a new setup")
        if checkpoint_ref is not None:
            raise ValueError("checkpoint_path cannot be combined with checkpoint")
        # The client may have no access to the server's filesystem.
        if not PurePosixPath(checkpoint_path).is_absolute():
            raise ValueError("checkpoint_path must be an absolute server path")
    execution_override: Execution | None = None
    if config is None and source is not None and set(portable) <= {"execution"}:
        if "execution" in portable:
            execution_override = record(Execution, portable["execution"], "execution")
            encode(execution_override)
        settings: TrainingSetup | ResolvedTraining | None = None
    else:
        settings = service._setup(config, portable)
    future: RunFuture[TrainingClient] = RunFuture(service.session_id, uuid4().hex)
    selection = PlanSelection(
        plan_name,
        resource_request,
        extracted_workers,
        wait_for_resources,
        execution_override or (settings.execution if settings is not None else None),
        initialize=settings.model.initialize if settings is not None else None,
        checkpoint=checkpoint_ref,
    )

    def create() -> TrainingClient:
        from .uploads import upload

        plan_ref = (
            upload(service, source, None).reference
            if isinstance(source, Path)
            else source
        )
        if plan_ref is not None:
            plan_ref = service._request(
                "POST", f"/v1/artifacts/{plan_ref.id}/select", ArtifactRef, selection
            )
        selected = resource_request
        selected_workers: tuple[Resources | None, ...] = extracted_workers
        if settings is None:
            assert plan_ref is not None
            resolved = (
                _resume_config(service, plan_ref, checkpoint_ref)
                if checkpoint_ref is not None
                else _plans_config(service, plan_ref)
            )
            if execution_override is not None:
                resolved = replace(resolved, execution=execution_override)
            if checkpoint_path is not None:
                resolved = _relocate_checkpoint(resolved, str(checkpoint_path))
        elif isinstance(settings, TrainingSetup) or settings.has_automatic_memory():
            # Describing sizes automatic memory budgets on the selected workers.
            preview = service._describe(
                TrainingDescription.request(settings, selected, selected_workers)
            )
            resolved, selected = preview.config, preview.resources
            if preview.worker_resources:
                selected_workers = tuple(preview.worker_resources)
        else:
            resolved = settings
        if plan_ref is not None and settings is not None:
            # Explicit settings can be described on a newer installation.
            # The Programs being registered were built by the saved revision.
            resolved = _with_capture_sources(resolved, _plans_config(service, plan_ref))
        creation = TrainingCreation(
            resolved,
            plans=plan_ref,
            checkpoint=checkpoint_ref,
            wait_for_resources=wait_for_resources,
            name=name,
            labels=frozen_labels,
            resources=selected,
            worker_resources=selected_workers,
        )
        encode(creation)
        route = f"/v1/runs/{service.session_id}/{future.run_id}"
        info = _info(
            service,
            service._transport.request("POST", route, creation).value,
            future.run_id,
        )
        if info.state in ("failed", "closed", "stopped"):
            display.update(service, info, final=True)
            raise CreationError(info)
        info = _ready(service, future.run_id, read_only=False, progress=display)
        return TrainingClient(service, info, resolved, _attach(service, info))

    service._work.submit(create, future=future)
    return future
