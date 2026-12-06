"""Saved resolved preparation jobs for the existing fresh-phase launcher."""

from __future__ import annotations

import fcntl
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from localmotion.artifacts.archive import Artifact
from localmotion.orchestration.launch.phases import PhaseInvocation, PhaseResult
from localmotion.training.components import Registry, load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    capture_inventory,
)
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.phases.launcher import run_phases
from localmotion.training.preparation.setup import resolve_plan_setup, resolve_training
from localmotion_client._records import names
from localmotion_client.protocol.training import ResolvedTraining

JOB_NAME = "preparation.lm"
BUNDLE_NAME = "training.lm"
PREBUILT_NAME = "prebuilt.lm"


@contextmanager
def _job_lock(root: Path) -> Iterator[None]:
    # Keep the inode after release: unlinking it could let another caller lock
    # a new inode while an existing waiter still owns the previous one.
    with (root / ".preparation.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("preparation job is already running") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


@dataclass(frozen=True)
class PreparationJob(Artifact):
    """Server-owned configuration; package names never come from compute requests.

    ``host_limit_bytes``, when given, is the host memory the run's workers may
    spend on what their Plans decide (each rank's spill pool and trace
    budget); Plan-set selection refuses a set that needs more.
    """

    artifact_kind: ClassVar[str] = "preparation_job"
    metadata_limit_bytes: ClassVar[int | None] = 16 << 20
    payload_limit_bytes: ClassVar[int | None] = 0
    packages: tuple[str, ...]
    config: ResolvedTraining
    host_limit_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "packages", names(self.packages, "component packages"))
        if not isinstance(self.config, ResolvedTraining):
            raise TypeError("preparation job requires a resolved training setup")
        if self.host_limit_bytes is not None and (
            type(self.host_limit_bytes) is not int or self.host_limit_bytes < 0
        ):
            raise ValueError("host_limit_bytes must be a nonnegative int or None")

    def resolve(self, *, prebuilt: bool = False) -> tuple[Registry, TemplateInventory]:
        registry = load_registry(self.packages)
        setup = (
            resolve_plan_setup(registry, self.config)
            if prebuilt
            else resolve_training(registry, config=self.config)
        )
        return registry, capture_inventory(prepare_layouts(setup))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "packages": list(self.packages),
            "config": self.config.to_dict(),
            "host_limit_bytes": self.host_limit_bytes,
        }

    @classmethod
    def from_dict(
        cls, value: dict[str, Any], *, payloads: Mapping[str, bytes] | None = None
    ) -> PreparationJob:
        if (
            payloads
            or set(value) != {"version", "packages", "config", "host_limit_bytes"}
            or type(value["version"]) is not int
            or value["version"] != 1
        ):
            raise ValueError("unsupported preparation job")
        return cls(
            value["packages"],
            ResolvedTraining.from_dict(value["config"]),
            value["host_limit_bytes"],
        )


def prepare_job(
    directory: str | Path,
    *,
    packages: Sequence[str],
    config: ResolvedTraining,
    environment: Mapping[str, str] | None = None,
    launch: Callable[[PhaseInvocation], PhaseResult] | None = None,
    host_limit_bytes: int | None = None,
) -> TrainingBundle:
    """Prepare on assigned workers, or load this job's completed bundle.

    The caller owns allocation admission, launch environment and the directory.
    ``host_limit_bytes`` bounds the host memory the selected Plans decide (see
    `PreparationJob`).
    This launches no training loop or persistent Executor and initializes no weights.
    Loading verifies archive integrity and the exact job configuration. The service
    calls ``bundle.recheck`` once at execution admission, for fresh and saved Plans.
    """
    with _run_job(
        directory,
        packages=packages,
        config=config,
        environment=environment,
        launch=launch,
        phases=("build", "measure", "communicate", "plan"),
        host_limit_bytes=host_limit_bytes,
    ) as (root, _):
        bundle = TrainingBundle.load(root / BUNDLE_NAME)
        if bundle.config != config:
            raise ValueError("completed bundle differs from the saved preparation job")
        return bundle


def measure_job(
    directory: str | Path,
    *,
    packages: Sequence[str],
    config: ResolvedTraining,
    environment: Mapping[str, str] | None = None,
    launch: Callable[[PhaseInvocation], PhaseResult] | None = None,
) -> Path:
    """Run the same preparation through measurement, without planning or workers.

    The directory retains every requested build case and its measured artifacts
    or recoverable rejection. Explicit invocation may reuse exact build/measure
    files; communication measurement runs on the assigned target workers.
    """
    with _run_job(
        directory,
        packages=packages,
        config=config,
        environment=environment,
        launch=launch,
        phases=("build", "measure", "communicate"),
    ) as (root, _):
        return root


@contextmanager
def _run_job(
    directory: str | Path,
    *,
    packages: Sequence[str],
    config: ResolvedTraining,
    environment: Mapping[str, str] | None,
    launch: Callable[[PhaseInvocation], PhaseResult] | None,
    phases: tuple[str, ...],
    host_limit_bytes: int | None = None,
) -> Iterator[tuple[Path, Registry]]:
    from localmotion.training.preparation.artifacts.measurement_reuse import (
        require_staged_reuse,
    )

    root = Path(directory).resolve()
    require_staged_reuse(root, config)
    requested = PreparationJob(tuple(packages), config, host_limit_bytes)
    registry, inventory = requested.resolve(prebuilt=(root / PREBUILT_NAME).is_file())
    created = False
    try:
        root.mkdir(parents=True)
        created = True
    except FileExistsError:
        if not (root / JOB_NAME).is_file():
            raise ValueError(
                "existing directory has no matching preparation job"
            ) from None
    with _job_lock(root):
        if created:
            requested.save(root / JOB_NAME)
        elif PreparationJob.load(root / JOB_NAME) != requested:
            raise ValueError("existing preparation job has different packages or setup")
        if not (root / BUNDLE_NAME).exists():
            ranks = inventory.layouts.setup.context.parallelism.world_size
            prebuilt = root / PREBUILT_NAME
            if prebuilt.is_file():
                if PreparationJob.load(prebuilt) != replace(
                    requested, host_limit_bytes=None
                ):
                    raise ValueError("staged prebuild differs from the requested job")
                print("Using prebuilt Programs for all logical ranks", flush=True)
                phases = tuple(phase for phase in phases if phase != "build")
            run_phases(
                "localmotion.training.preparation.phases",
                root,
                "all",
                ranks=ranks,
                preparation_ranks=ranks,
                phases=phases,
                environment=environment,
                launch=launch,
            )
        yield root, registry


def load_job(directory: str | Path) -> tuple[Path, Registry, TemplateInventory]:
    from localmotion.training.preparation.artifacts.measurement_reuse import (
        require_staged_reuse,
    )

    root = Path(directory)
    job = PreparationJob.load(root / JOB_NAME)
    require_staged_reuse(root, job.config)
    registry, inventory = job.resolve(prebuilt=(root / PREBUILT_NAME).is_file())
    return root, registry, inventory
