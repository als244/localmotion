"""Compose admitted node-owned children with the existing startup barrier."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from localmotion.orchestration.capture.files import (
    CaptureFiles,
    capture_worker_environment,
)
from localmotion.orchestration.launch.admission import NodeLease
from localmotion.orchestration.launch.connected import ConnectedProcess
from localmotion.orchestration.launch.diagnostics import exit_status, startup_detail
from localmotion.orchestration.launch.log_files import LogFiles
from localmotion.orchestration.launch.processes import (
    training_worker_environment,
    worker_command,
)

from .channel import write_message
from .group import WorkerGroup
from .protocol import CODEC, WorkerLaunch
from .startup import WorkerStartupConnection, start_workers


@dataclass(frozen=True)
class WorkerProcess:
    """Owned by the supplied node lease; this record cannot release its resources."""

    child: ConnectedProcess
    startup: WorkerStartupConnection


def launch_worker(
    lease: NodeLease,
    device_id: str,
    launch: WorkerLaunch,
    *,
    environment: Mapping[str, str],
    files: Path,
    outputs: Path,
    cache: Path,
    logs: LogFiles,
    cwd: Path,
    startup_timeout: float = 120,
    checksum_cache: Path | None = None,
    capture: CaptureFiles | None = None,
) -> WorkerProcess:
    """Launch only inside an existing complete resource claim.

    The node daemon owns filesystem roots, component packages, rendezvous and all file
    grants. Its claim includes process/artifact overhead beyond these pool/staging
    lower bounds. This helper never discovers or invents allocation capacity.
    """
    CODEC.encode(launch)  # Complete bounded metadata check before any child launch.
    logs.check(lease, device_id)
    if capture is not None:
        capture.check(lease, device_id)
    startup = launch.startup
    if (
        lease.request.devices.get(device_id, 0) < startup.device_bytes
        or lease.request.host_bytes
        < startup.spill_bytes + startup.staging_bytes + startup.diagnostics_bytes
    ):
        raise ValueError("worker pools/staging exceed the existing node claim")
    world = len(startup.logical_by_worker)
    rendezvous = environment.get("LOCALMOTION_RENDEZVOUS")
    if rendezvous:
        parsed = urlsplit(rendezvous)
        if (
            parsed.scheme != "file"
            or parsed.netloc
            or not parsed.path.startswith("/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("local worker rendezvous requires an absolute file URI")
    if (
        world > 1
        and not rendezvous
        and (
            not environment.get("MASTER_ADDR")
            or not environment.get("MASTER_PORT", "").isdecimal()
            or not 0 < int(environment["MASTER_PORT"]) < 65536
        )
    ):
        raise ValueError("multiple workers require an explicit node daemon rendezvous")

    def command(descriptor: int) -> list[str]:
        extra = (
            () if capture is None else ("--profiler-progress", capture.progress_path)
        )
        checksums = (
            () if checksum_cache is None else ("--checksum-cache", checksum_cache)
        )
        worker = worker_command(
            "localmotion.training.worker.bootstrap",
            (
                "--control-fd",
                descriptor,
                "--files",
                files,
                "--outputs",
                outputs,
                "--cache",
                cache,
                *checksums,
                *extra,
            ),
        )
        return worker if capture is None else capture.command(worker)

    child_environment = training_worker_environment(
        environment,
        rank=startup.logical_by_worker.index(startup.scope.rank),
        world_size=world,
    )
    if capture is not None:
        child_environment = capture_worker_environment(
            child_environment, capture.directory / "tmp"
        )
    child = lease.launch(
        device_id,
        command,
        environment=child_environment,
        directory=logs.directory,
        cwd=cwd,
        log_limit_bytes=logs.limit_bytes,
        startup_timeout=startup_timeout,
        shutdown_grace_seconds=5 if capture is None else capture.limits.finish_seconds,
        wrapped=capture is not None,
    )
    try:
        if capture is not None:
            capture.launched(child.process)
        write_message(child.stream, launch)
        return WorkerProcess(
            child,
            WorkerStartupConnection(
                startup,
                child.stream,
                child.stream,
                node=lease.node_id,
                diagnose=lambda: startup_detail(
                    exit_status(child.process), logs.directory / "stderr.log"
                ),
            ),
        )
    except BaseException:
        child.close()
        raise


def start_processes(
    processes: Mapping[int, WorkerProcess], *, stop: Callable[[], None]
) -> WorkerGroup:
    """Only verified all-worker readiness removes startup transport deadlines."""
    group = start_workers(
        {rank: process.startup for rank, process in processes.items()}, stop=stop
    )
    try:
        for process in processes.values():
            process.child.ready()
    except BaseException:
        group.close()
        raise
    return group
