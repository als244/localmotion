"""Build the logical ranks on one GPU and hand their Programs to another allocation."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from localmotion.artifacts._bounded_io import _BoundedWriter
from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.rank_reuse import RankCaptures
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.phases.job import (
    JOB_NAME,
    PREBUILT_NAME,
    PreparationJob,
)
from localmotion.training.preparation.setup import resolve_training
from localmotion_client.protocol.setup import TrainingSetup
from localmotion_client.protocol.training import ResolvedTraining


def prebuild_training(
    directory: str | Path,
    settings: TrainingSetup | ResolvedTraining | None = None,
    *,
    packages: Sequence[str] = ("localmotion-workloads",),
    **setup: Any,
) -> Path:
    """Publish a portable directory of unfinalized Programs on one physical GPU.

    The settings describe the eventual training world. Each logical rank gets
    its own exact templates and ownership. Ranks with equivalent capture inputs
    share one compilation on cuda:0. The destination appears only when every
    Program has been saved. Pass this directory to ``Server(prebuilt_directory=...)``
    on the target allocation with the same installed sources, CUDA capability
    and toolchain. It finalizes kernels and measures them on the profiling GPUs.

    Parameters
    ----------
    directory : str or pathlib.Path
        New destination directory on a filesystem of your choice.
    settings : TrainingSetup or ResolvedTraining, optional
        Portable or resolved training configuration.
    packages : sequence of str, optional
        Installed workload distributions, as on the profiling service.
    **setup : dict
        Training settings such as ``model``, ``parallelism``, and ``batch``
        when supplying the configuration by keyword.

    Returns
    -------
    pathlib.Path
        The published directory, including every logical rank's Programs.
    """
    from localmotion.training.preparation.capture.build import build_template

    destination = Path(directory).absolute()
    if destination.exists():
        raise FileExistsError(destination)
    registry = load_registry(packages)
    resolved = resolve_training(registry, settings, **setup)
    inventory = capture_inventory(prepare_layouts(resolved))
    rank_map = {rank: rank for rank in range(resolved.context.parallelism.world_size)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "build"
        programs = stage / "programs"
        rank_captures = RankCaptures(programs) if len(rank_map) > 1 else None
        for index, (key, template) in enumerate(inventory.templates.items(), 1):
            print(
                f"Build {index}/{len(inventory.templates)} on cuda:0 "
                f"for logical rank {template.binding.logical_rank}, {key[:12]}",
                flush=True,
            )
            build_template(
                registry,
                inventory,
                key,
                target="cuda:0",
                rank_map=rank_map,
                finalize=False,
                rank_captures=rank_captures,
            ).save(programs / f"{key}.lm")
        PreparationJob(tuple(packages), resolved.config).save(stage / PREBUILT_NAME)
        stage.rename(destination)
    return destination


def stage_prebuilt(
    source: Path,
    root: Path,
    requested: PreparationJob,
    *,
    max_disk_bytes: int,
    max_files: int,
) -> None:
    """Give a fresh job private copies. Profiling finalizes these files in place."""
    if root.exists():
        raise FileExistsError(root)
    built = PreparationJob.load(source / PREBUILT_NAME)
    if built != replace(requested, host_limit_bytes=None):
        raise ValueError("prebuilt Programs belong to different packages or settings")
    _, inventory = requested.resolve()
    # Job directory, programs directory, both manifests and the job lock.
    count = len(inventory.templates) + 5
    if count > max_files:
        raise ValueError("prebuilt Programs exceed the preparation file-count envelope")
    remaining = max_disk_bytes - 4096 * count
    if remaining <= 0:
        raise ValueError("prebuilt Programs exceed the preparation disk envelope")
    with TemporaryDirectory(dir=root.parent) as temporary:
        stage = Path(temporary) / "job"
        for name, manifest in ((PREBUILT_NAME, built), (JOB_NAME, requested)):
            path = stage / name
            manifest.save(path, max_bytes=remaining)
            remaining -= path.stat().st_size
        programs = stage / "programs"
        programs.mkdir()
        for key in inventory.templates:
            path = source / "programs" / f"{key}.lm"
            if not path.is_file() or path.is_symlink():
                raise ValueError(
                    f"prebuilt Programs are missing a regular file for {key}"
                )
            size = path.stat().st_size
            if size > remaining:
                raise ValueError(
                    "prebuilt Programs exceed the preparation disk envelope"
                )
            with path.open("rb") as reader, (programs / path.name).open("xb") as writer:
                shutil.copyfileobj(
                    reader, _BoundedWriter(writer, size), length=64 << 10
                )
                if writer.tell() != size:
                    raise ValueError(f"prebuilt Program changed during staging: {key}")
            remaining -= size
        stage.rename(root)
