from __future__ import annotations

import sys
from pathlib import Path

import pytest

from localmotion.libraries import (
    LIBRARY_DIRECTORY_ENVIRONMENT,
    library_candidates,
    localmotion_library_path,
)
from localmotion.runtime.configuration import adapter_path


def _editable_checkout(tmp_path: Path) -> Path:
    package = tmp_path / "project" / "src" / "localmotion"
    package.mkdir(parents=True)
    (tmp_path / "project" / "pyproject.toml").touch()
    (tmp_path / "project" / "CMakeLists.txt").touch()
    return package


@pytest.mark.parametrize("platform,suffix", [("linux", ".so"), ("darwin", ".dylib")])
def test_packaged_and_editable_candidates_have_stable_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    suffix: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv(LIBRARY_DIRECTORY_ENVIRONMENT, raising=False)
    package = _editable_checkout(tmp_path)

    candidates = library_candidates(
        "liblocalmotion_example.so",
        package_root=package,
    )

    assert candidates[0] == package / "lib" / f"liblocalmotion_example{suffix}"
    assert candidates[1].name == f"liblocalmotion_example{suffix}"
    assert candidates[1].parent.name.startswith("cp")
    assert len(candidates) == 2


def test_no_build_directory_is_searched_unless_it_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale library somewhere the loader merely knows about is silently wrong."""

    monkeypatch.delenv(LIBRARY_DIRECTORY_ENVIRONMENT, raising=False)
    package = _editable_checkout(tmp_path)
    stale = tmp_path / "project" / "build" / "dev"

    candidates = library_candidates(
        "liblocalmotion_example.so",
        package_root=package,
    )

    assert stale not in {candidate.parent for candidate in candidates}


@pytest.mark.parametrize("platform,suffix", [("linux", ".so"), ("darwin", ".dylib")])
def test_a_named_directory_is_searched_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    suffix: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    package = _editable_checkout(tmp_path)
    named = tmp_path / "elsewhere"
    monkeypatch.setenv(LIBRARY_DIRECTORY_ENVIRONMENT, str(named))

    candidates = library_candidates(
        "liblocalmotion_example.so",
        package_root=package,
    )

    assert candidates[0] == named / f"liblocalmotion_example{suffix}"
    assert len(candidates) == 3


def test_editable_build_libraries_are_discovered_without_environment() -> None:
    library = localmotion_library_path()
    if library is None:
        pytest.skip("the editable library has not been built")

    if sys.platform == "darwin":
        assert library.name.startswith("liblocalmotion.") and library.suffix == ".dylib"
    else:
        assert library.name.startswith("liblocalmotion.so")
    try:
        adapter = adapter_path(None)
    except RuntimeError:
        pytest.skip("the optional PyTorch adapter has not been built")
    assert adapter.name == (
        "liblocalmotion_pytorch.dylib"
        if sys.platform == "darwin"
        else "liblocalmotion_pytorch.so"
    )


def test_native_check_reports_repair_before_work(monkeypatch):
    from localmotion import libraries

    def mismatch():
        raise RuntimeError("LocalMotion ABI mismatch")

    monkeypatch.setattr(libraries, "load_localmotion_library", mismatch)
    with pytest.raises(RuntimeError, match=r"ABI mismatch.*setup\.sh"):
        libraries.verify_libraries()


def test_native_check_does_not_require_an_adapter_for_cpu(monkeypatch):
    from localmotion import libraries
    from localmotion.runtime import configuration

    if localmotion_library_path() is None:
        pytest.skip("requires compiled native library")

    def missing(_):
        raise RuntimeError("missing adapter")

    monkeypatch.setattr(configuration, "adapter_path", missing)
    libraries.verify_libraries()
    with pytest.raises(RuntimeError, match=r"missing adapter.*setup\.sh"):
        libraries.verify_libraries(training=True)
