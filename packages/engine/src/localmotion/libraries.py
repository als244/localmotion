"""Deterministic discovery of LocalMotion's installed libraries."""

from __future__ import annotations

import ctypes
import os
import sys
import sysconfig
from functools import cache
from pathlib import Path
from typing import Final

from localmotion.status import ABI_VERSION

_PACKAGE_ROOT = Path(__file__).resolve().parent

#: Names a directory to search before the installed and editable locations.
#: Nothing outside those two is searched unless this says so: a stale build
#: left in a directory the loader happened to know about is silently wrong,
#: and slow or subtly incompatible in ways that look like the code's fault.
LIBRARY_DIRECTORY_ENVIRONMENT: Final = "LOCALMOTION_LIBRARY_DIRECTORY"

_LIBRARY: Final = (
    "liblocalmotion.dylib" if sys.platform == "darwin" else "liblocalmotion.so"
)


def library_candidates(
    filename: str,
    *,
    package_root: Path = _PACKAGE_ROOT,
) -> tuple[Path, ...]:
    """Return explicit, installed and editable locations with library suffixes."""

    if sys.platform == "darwin" and filename.endswith(".so"):
        filename = filename.removesuffix(".so") + ".dylib"
    candidates: list[Path] = []
    override = os.environ.get(LIBRARY_DIRECTORY_ENVIRONMENT)
    if override:
        candidates.append(Path(override).expanduser() / filename)
    candidates.append(package_root / "lib" / filename)
    project = _editable_project_root(package_root)
    if project is not None:
        python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        platform_tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        wheel_tag = f"{python_tag}-{python_tag}-{platform_tag}"
        candidates.append(project / "build" / wheel_tag / filename)
    return tuple(candidates)


def resolve_library(
    filename: str,
) -> Path | None:
    """Resolve a package-owned or configured editable-build artifact."""

    for candidate in library_candidates(filename):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _editable_project_root(package_root: Path) -> Path | None:
    source_root = package_root.parent
    if source_root.name != "src":
        return None
    project = source_root.parent
    if (
        not (project / "pyproject.toml").is_file()
        or not (project / "CMakeLists.txt").is_file()
    ):
        return None
    return project


@cache
def load_localmotion_library() -> ctypes.CDLL:
    """Load the C library once and check its ABI version."""

    path = resolve_library(_LIBRARY)
    if path is None:
        raise RuntimeError(
            f"{_LIBRARY} was not found; install LocalMotion, build the editable "
            f"checkout, or set {LIBRARY_DIRECTORY_ENVIRONMENT}"
        )
    library = ctypes.CDLL(str(path))
    library.localmotion_abi_version.argtypes = []
    library.localmotion_abi_version.restype = ctypes.c_uint32
    found = int(library.localmotion_abi_version())
    if found != ABI_VERSION:
        raise RuntimeError(
            f"LocalMotion ABI mismatch: Python expects {ABI_VERSION}, "
            f"{path} has {found}"
        )
    return library


def verify_libraries(*, training: bool = False) -> None:
    """Check the compiled interfaces before a service or preparation phase starts.

    The probe never installs an allocator, creates a device context or
    reserves a pool.

    Parameters
    ----------
    training : bool, optional
        Also check the PyTorch adapter and accelerator backend on a training
        host. By default check the core library, planner and simulator.

    Raises
    ------
    RuntimeError
        If a required library or entry point is missing or incompatible.
    """
    try:
        load_localmotion_library()
        from localmotion.planning.memory_search.capi import planner_api
        from localmotion.simulator.capi import simulator_api

        planner_api()
        simulator_api()
        if training:
            # PyTorch must provide the shared objects used by its adapter.
            import torch  # noqa: F401

            from localmotion.runtime.bootstrap import _backend_path, _load_adapter
            from localmotion.runtime.configuration import adapter_path

            _load_adapter(adapter_path(None))
            backend = ctypes.CDLL(str(_backend_path(None)))
            for name in ("localmotion_backend_create", "localmotion_backend_destroy"):
                getattr(backend, name)
    except (AttributeError, ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            f"LocalMotion library check failed: {error}. Reinstall the matching "
            "engine or rebuild the checkout with ./scripts/setup.sh."
        ) from error


def localmotion_library_path() -> Path | None:
    """Return the selected library without loading it."""

    return resolve_library(_LIBRARY)


__all__ = [
    "LIBRARY_DIRECTORY_ENVIRONMENT",
    "library_candidates",
    "load_localmotion_library",
    "localmotion_library_path",
    "resolve_library",
    "verify_libraries",
]
