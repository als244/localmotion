"""Reuse full schedule validation across processes in the same installation."""

from __future__ import annotations

import hashlib
import os
import stat
import zipfile
from collections.abc import Sequence
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import BinaryIO

from localmotion._files import atomic_text
from localmotion.artifacts._values import digest
from localmotion.artifacts.collection import variant_collection
from localmotion.diagnostics.progress import event
from localmotion.libraries import localmotion_library_path
from localmotion.training.components import Registry, load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.validation import (
    bind_bundle,
    recheck_bundle,
)
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    capture_inventory,
    validate_template,
)
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.identity import setup_sources
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.preparation.setup import ResolvedSetup, resolve_plan_setup


@cache
def _library_checksum() -> str | None:
    library = localmotion_library_path()
    if library is None:
        return None
    with library.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validation_receipt(checksum: str, inventory: TemplateInventory) -> Path | None:
    """Locate the deployment's record for these bytes, validators and contracts."""
    try:
        library_checksum = _library_checksum()
        if library_checksum is None:
            return None
        configured = os.environ.get("LOCALMOTION_PLAN_VALIDATION_CACHE")
        root = (
            Path(configured)
            if configured
            else Path.home() / ".cache" / "localmotion" / "validated-plans"
        )
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        facts = root.lstat()
        if (
            not stat.S_ISDIR(facts.st_mode)
            or facts.st_uid != os.geteuid()
            or facts.st_mode & 0o022
        ):
            return None
    except OSError:
        return None
    setup = inventory.layouts.setup
    sources = [
        *setup_sources(),
        setup.model.source,
        setup.objective.source,
        setup.preset.source,
    ]
    if setup.optimizer is not None:
        sources.append(setup.optimizer.source)
    identity = digest(
        {
            "validation_version": 1,
            "archive": checksum,
            "validation_library": library_checksum,
            "sources": [source.to_dict() for source in sources],
            "templates": sorted(inventory.templates),
        }
    )
    return root / identity


def _recorded(receipt: Path | None) -> bool:
    if receipt is None:
        return False
    try:
        with os.fdopen(
            os.open(receipt, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as stream:
            facts = os.fstat(stream.fileno())
            return (
                stat.S_ISREG(facts.st_mode)
                and facts.st_uid == os.geteuid()
                and not facts.st_mode & 0o022
                and facts.st_size == 64
                and stream.read(65) == receipt.name.encode("ascii")
            )
    except OSError:
        return False


def admit_saved_bundle(
    bundle: TrainingBundle, checksum: str, setup: ResolvedSetup
) -> PreparedPlans:
    """Admit the exact immutable archive whose checksum the owner verified."""
    inventory = capture_inventory(prepare_layouts(setup))
    receipt = _validation_receipt(checksum, inventory)
    if _recorded(receipt):
        family = bind_bundle(bundle, inventory)
        for key, source in bundle.sources.items():
            validate_template(inventory.templates[key], source.program)
        event("Reused schedule validation for this saved Plan")
        return family
    family = recheck_bundle(bundle, inventory)
    if receipt is not None:
        # A read-only cache still permits a fully verified run.
        with suppress(OSError):
            atomic_text(receipt, receipt.name)
    return family


def _validate_stream(stream: BinaryIO, checksum: str, registry: Registry) -> None:
    stream.seek(0)
    bundle = TrainingBundle.load(stream)
    setup = resolve_plan_setup(registry, bundle.config, check_weights=False)
    admit_saved_bundle(bundle, checksum, setup)


def validate_archive(path: Path, registry: Registry) -> None:
    """Validate each distinct executable that the archive makes selectable."""
    with path.open("rb") as source, zipfile.ZipFile(source) as archive:
        collection = variant_collection(archive, "plans")
        if collection is None:
            source.seek(0)
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
            _validate_stream(source, checksum, registry)
            return
        checked: set[str] = set()
        for name, description in collection.files.items():
            checksum = description["sha256"]
            with collection.open(name) as member:
                collection.verify(name, member)
                if checksum not in checked:
                    _validate_stream(member, checksum, registry)
                    checked.add(checksum)


def validate_plans(
    path: str | Path = "plans.lm",
    *,
    packages: Sequence[str] = ("localmotion-workloads",),
) -> None:
    """Validate saved executable schedules on CPU before starting GPU workers.

    This uses recorded model metadata without accessing pretrained weights.
    CPU planning does this automatically. For a plan copied from another machine,
    call this once on the execution installation. A fresh service using the same
    user cache can then skip schedule replay. Validation raises on incompatible
    plans and checks every named executable in a collection.

    Parameters
    ----------
    path : str or pathlib.Path, default "plans.lm"
        Executable training plan archive.
    packages : sequence of str
        Installed packages providing the model, objective and optimizer.
    """
    validate_archive(Path(path), load_registry(packages))
