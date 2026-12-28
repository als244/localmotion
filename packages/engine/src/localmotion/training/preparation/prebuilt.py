"""Build the logical ranks on one GPU and hand their Programs to another allocation."""

from __future__ import annotations

import shutil
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, cast

from localmotion.artifacts._bounded_io import _BoundedWriter
from localmotion.artifacts._values import digest
from localmotion.artifacts.collection import (
    BUILD_FORMAT,
    PhaseCollection,
    variant_collection,
    write_collection,
    write_variants,
)
from localmotion.libraries import verify_libraries
from localmotion.training.components import Registry, load_registry
from localmotion.training.preparation.capture.rank_reuse import RankCaptures
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.phases.job import (
    JOB_NAME,
    PREBUILT_NAME,
    PreparationJob,
)
from localmotion.training.preparation.setup import (
    ResolvedSetup,
    capture_config,
    resolve_training,
)
from localmotion_client.config import BuildCandidates, Memory
from localmotion_client.protocol.preparation import ResolvedPreparation
from localmotion_client.protocol.setup import TrainingSetup, training_request
from localmotion_client.protocol.training import ResolvedTraining


def build_training(
    directory: str | Path = "builds.lm",
    settings: TrainingSetup | ResolvedTraining | None = None,
    *,
    build_candidates: BuildCandidates | None = None,
    packages: Sequence[str] = ("localmotion-workloads",),
    **setup: Any,
) -> Path:
    """Build all logical ranks on one physical GPU and publish their Programs.

    The settings describe the eventual training world. Each logical rank gets
    its own exact templates and ownership. Ranks with equivalent capture inputs
    share one compilation on cuda:0. The destination appears only when every
    Program has been saved. Pass the result to `ServiceClient.measure_training`
    on the target allocation with compatible workload components, device capability
    and compiler toolchain. Measure finalizes and times kernels on those GPUs.

    Parameters
    ----------
    directory : str or pathlib.Path, default "builds.lm"
        New destination. A path ending in ``.lm`` writes one portable file
        containing the build manifest and all rank Programs. Other paths
        publish the same contents as a directory.
    settings : TrainingSetup or ResolvedTraining, optional
        Portable or resolved training configuration.
    build_candidates : BuildCandidates, optional
        Input shapes and policies to compile for comparison during planning.
    packages : sequence of str, optional
        Installed workload distributions, as on the measurement service.
    **setup
        Supply the fields of `TrainingSetup` directly to describe a workload
        by keyword. Supply ``model`` and ``objective``. Set physical input bounds
        in ``build_candidates`` and the update-wide batch in `plan_training`.

    Returns
    -------
    pathlib.Path
        The published build file or directory.
    """
    destination = Path(directory).absolute()
    if destination.exists():
        raise FileExistsError(destination)
    verify_libraries()
    if build_candidates is not None:
        setup["build_candidates"] = build_candidates
    registry = load_registry(packages)
    choices: tuple[ResolvedSetup, ...]
    if isinstance(settings, ResolvedTraining):
        choices = (resolve_training(registry, capture_config(settings), **setup),)
    else:
        requests = training_request(settings, setup).by_layout()
        resolved = []
        for request in requests:
            options = request.phase_options
            if options is not None and options.candidates.microbatch_limits:
                # The same workload may also be used by a combined service call.
                request = replace(request, global_batch=None)
            resolved.append(resolve_training(registry, request))
        choices = tuple(resolved)
    if sum(len(choice.config.preparation.cases) for choice in choices) > 256:
        raise ValueError("build-case expansion exceeds configured limit 256")
    if len(choices) == 1:
        _build_layout(destination, choices[0], registry, packages)
    else:
        if destination.suffix != ".lm":
            raise ValueError(
                "multiple layouts require a portable builds.lm destination"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            root = Path(temporary)
            (root / "variants").mkdir()
            variants = []
            for index, choice in enumerate(choices):
                layout = choice.config.parallelism
                name = f"ranks-{layout.world_size}-{digest(layout.to_dict())[:10]}"
                print(
                    f"Building layout {index + 1}/{len(choices)} · {name}", flush=True
                )
                _build_layout(
                    root / "variants" / f"{index}.lm", choice, registry, packages
                )
                variants.append({"name": name})
            write_variants(root / "builds.lm", "build", root, variants)
            destination.hardlink_to(root / "builds.lm")
    return destination


def _build_layout(
    destination: Path,
    resolved: ResolvedSetup,
    registry: Registry,
    packages: Sequence[str],
) -> None:
    from localmotion.training.preparation.capture.build import build_template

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
        if destination.suffix == ".lm":
            bundle = Path(temporary) / "builds.lm"
            with zipfile.ZipFile(bundle, "x") as archive:
                names = [
                    PREBUILT_NAME,
                    *(f"programs/{k}.lm" for k in inventory.templates),
                ]
                write_collection(
                    archive, stage, names, {"format": BUILD_FORMAT, "version": 2}
                )
            # Publish only a complete archive, including when two builds race.
            destination.hardlink_to(bundle)
        else:
            stage.rename(destination)


prebuild_training = build_training


@contextmanager
def _contents(
    source: Path | BinaryIO, max_disk_bytes: int, max_files: int
) -> Iterator[Path | zipfile.Path | PhaseCollection]:
    if isinstance(source, Path):
        if source.is_dir():
            yield source
            return
        if not source.is_file():
            raise ValueError("prebuilt Programs require a regular archive")
        size = source.stat().st_size
    else:
        size = source.seek(0, 2)
        source.seek(0)
    if size > max_disk_bytes:
        raise ValueError("prebuilt Programs exceed the preparation disk envelope")
    with zipfile.ZipFile(source) as archive:
        if "manifest.json" in archive.namelist():
            yield PhaseCollection(archive, kind=BUILD_FORMAT, max_files=max_files)
            return
        entries = archive.infolist()
        if len(entries) > max_files:
            raise ValueError(
                "prebuilt Programs exceed the preparation file-count envelope"
            )
        if (
            PREBUILT_NAME not in archive.namelist()
            or len({entry.filename for entry in entries}) != len(entries)
            or any(entry.compress_type != zipfile.ZIP_STORED for entry in entries)
        ):
            raise ValueError("invalid prebuilt archive members")
        yield zipfile.Path(archive)


@contextmanager
def _member(
    root: Path | zipfile.Path | PhaseCollection, name: str
) -> Iterator[tuple[BinaryIO, int]]:
    if isinstance(root, PhaseCollection):
        with root.open(name) as stream:
            yield stream, root.files[name]["size_bytes"]
        return
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"prebuilt Programs are missing a regular file for {name}")
    size = (
        path.stat().st_size
        if isinstance(path, Path)
        else path.root.getinfo(path.at).file_size
    )
    with path.open("rb") as reader:
        yield cast(BinaryIO, reader), size


def _built_job(
    contents: Path | zipfile.Path | PhaseCollection, max_bytes: int
) -> PreparationJob:
    with _member(contents, PREBUILT_NAME) as (stream, size):
        if size > max_bytes:
            raise ValueError("prebuilt manifest exceeds the preparation disk envelope")
        if isinstance(contents, PhaseCollection):
            contents.verify(PREBUILT_NAME, stream)
            stream.seek(0)
        return PreparationJob.load(stream, max_payload_bytes=0)


def read_build_config(source: Path) -> ResolvedTraining:
    """Size the measurement allocation without loading the embedded Programs."""
    size = source.stat().st_size
    # An exported job contains only its bounded metadata and ZIP framing.
    from localmotion_client.protocol.codec import MAX_METADATA_BYTES

    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            group = variant_collection(archive, "build")
            if group is not None:

                def configs() -> Iterator[ResolvedTraining]:
                    for member in group.files:
                        with (
                            group.open(member) as stream,
                            _contents(
                                stream, group.files[member]["size_bytes"], 1 << 16
                            ) as child,
                        ):
                            yield _built_job(child, 2 * MAX_METADATA_BYTES).config

                return max(configs(), key=lambda config: config.parallelism.world_size)
    with _contents(source, max_disk_bytes=size, max_files=1 << 16) as contents:
        return _built_job(contents, 2 * MAX_METADATA_BYTES).config


def target_build_settings(
    built: ResolvedTraining, requested: ResolvedTraining
) -> ResolvedTraining:
    """Apply target memory sizes and explicit measurement settings to one layout."""

    def memory(original: Memory, target: Memory) -> Memory:
        return Memory(
            original.device_gib or target.device_gib,
            original.spill_gib or target.spill_gib,
        )

    def phase(
        original: ResolvedPreparation, target: ResolvedPreparation
    ) -> ResolvedPreparation:
        if target.origins.get("measurement") != "explicit":
            return original
        return replace(
            original,
            measurement=target.measurement,
            origins={**original.origins, "measurement": "explicit"},
        )

    if built.parallelism.world_size > requested.parallelism.world_size or len(
        built.workers
    ) > len(requested.workers):
        raise ValueError("build layout exceeds the number of measurement workers")
    workers = []
    for original, target in zip(
        built.workers, requested.workers[: len(built.workers)], strict=True
    ):
        if (original.preparation is None) != (target.preparation is None):
            raise ValueError("incompatible per-worker preparation settings")
        worker_phase = original.preparation
        if worker_phase is not None and target.preparation is not None:
            worker_phase = phase(worker_phase, target.preparation)
        workers.append(
            replace(
                original,
                memory=memory(original.memory, target.memory),
                preparation=worker_phase,
            )
        )
    shared = phase(built.preparation, requested.preparation)
    origins = dict(built.origins)
    if shared != built.preparation:
        origins["preparation.measurement"] = "explicit"
    for name in ("device_gib", "spill_gib"):
        if getattr(built.memory, name) == 0 and getattr(requested.memory, name) > 0:
            origins[f"memory.{name}"] = "engine_default"
    return replace(
        built,
        memory=memory(built.memory, requested.memory),
        preparation=shared,
        workers=workers,
        origins=origins,
    )


def stage_prebuilt(
    source: Path | BinaryIO,
    root: Path,
    requested: PreparationJob,
    *,
    max_disk_bytes: int,
    max_files: int,
) -> None:
    """Give a fresh job private copies. Measurement finalizes these files in place."""
    if root.exists():
        raise FileExistsError(root)
    with (
        _contents(source, max_disk_bytes, max_files) as contents,
        TemporaryDirectory(dir=root.parent) as temporary,
    ):
        built = _built_job(contents, max_disk_bytes)
        if (
            built.packages != requested.packages
            or target_build_settings(built.config, requested.config) != requested.config
        ):
            raise ValueError(
                "prebuilt Programs belong to different packages or settings"
            )
        _, inventory = requested.resolve(prebuilt=True)
        # Job directory, programs directory, both manifests and the job lock.
        count = len(inventory.templates) + 5
        if count > max_files:
            raise ValueError(
                "prebuilt Programs exceed the preparation file-count envelope"
            )
        remaining = max_disk_bytes - 4096 * count
        if remaining <= 0:
            raise ValueError("prebuilt Programs exceed the preparation disk envelope")
        if not isinstance(contents, Path):
            expected = {
                PREBUILT_NAME,
                *(f"programs/{k}.lm" for k in inventory.templates),
            }
            names = (
                set(contents.files)
                if isinstance(contents, PhaseCollection)
                else {entry.filename for entry in contents.root.infolist()}
            )
            if names != expected:
                raise ValueError(
                    "prebuilt archive members differ from the requested Programs"
                )
        stage = Path(temporary) / "job"
        for name, manifest in (
            (PREBUILT_NAME, replace(requested, host_limit_bytes=None)),
            (JOB_NAME, requested),
        ):
            manifest_path = stage / name
            manifest.save(manifest_path, max_bytes=remaining)
            remaining -= manifest_path.stat().st_size
        programs = stage / "programs"
        programs.mkdir()
        for key in inventory.templates:
            member = f"programs/{key}.lm"
            with _member(contents, member) as (reader, size):
                if size > remaining:
                    raise ValueError(
                        "prebuilt Programs exceed the preparation disk envelope"
                    )
                with (stage / member).open("xb") as writer:
                    bounded = _BoundedWriter(writer, size)
                    if isinstance(contents, PhaseCollection):
                        contents.verify(member, reader, cast(BinaryIO, bounded))
                    else:
                        shutil.copyfileobj(reader, bounded, length=64 << 10)
                    if writer.tell() != size:
                        raise ValueError(
                            f"prebuilt Program changed during staging: {key}"
                        )
            remaining -= size
        stage.rename(root)


def measure_layouts(
    collection: PhaseCollection,
    root: Path,
    requested: PreparationJob,
    *,
    measure: Callable[[ResolvedTraining, Path, int, int, int, int], None],
    max_disk_bytes: int,
    max_files: int,
) -> Path:
    """Measure one layout at a time, then publish their measurements together."""
    from localmotion_client.protocol.codec import MAX_METADATA_BYTES

    members = root / "variants"
    members.mkdir()
    remaining_bytes = max_disk_bytes - 2 * 4096
    remaining_files = max_files - 2
    rows = collection.manifest["variants"]
    job_root = root / "preparation"
    for index, row in enumerate(rows):
        member = row["file"]
        with collection.open(member) as stream:
            collection.verify(member, stream)
            stream.seek(0)
            with _contents(stream, remaining_bytes, remaining_files) as child:
                build = _built_job(child, 2 * MAX_METADATA_BYTES)
            config = target_build_settings(build.config, requested.config)
            stream.seek(0)
            stage_prebuilt(
                stream,
                job_root,
                replace(requested, config=config),
                max_disk_bytes=remaining_bytes,
                max_files=remaining_files,
            )
        destination = members / f"{index}.lm"
        measure(config, destination, remaining_bytes, remaining_files, index, len(rows))
        remaining_bytes -= 4096 + destination.stat().st_size
        remaining_files -= 1
        shutil.rmtree(job_root)
    output = root / "measurements.lm"
    write_variants(
        output,
        "measure",
        root,
        [{"name": r["name"]} for r in rows],
        max_bytes=remaining_bytes,
    )
    return output
