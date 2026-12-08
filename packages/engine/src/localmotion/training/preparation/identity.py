"""Portable source identities for CPU setup semantics, independent of hardware."""

from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import localmotion_client
from localmotion_client.config import Execution
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.training import ResolvedTraining


def without_initialization(config: ResolvedTraining) -> ResolvedTraining:
    """Compare computation settings independently of initialization and run options.

    Every compute source, control, capability, seed and memory policy remains
    exact. Profiling and restore verification do not change graphs or schedules.
    Host headroom is rechecked before worker admission.
    Installed hooks and captures must still be rechecked before executable reuse.
    """
    return replace(
        config.with_run_options(Execution()),
        model=replace(config.model, initialize=None),
        reference_component=None,
        component_sources={
            key: value
            for key, value in config.component_sources.items()
            if key != "reference"
        },
        origins={},
        preparation=replace(config.preparation, origins={}),
    )


@lru_cache(maxsize=1)
def setup_sources() -> tuple[ComponentSource, ComponentSource]:
    """Pin Python components/defaults; runtime compatibility is separate.

    Hash relative paths and bytes, not Git heads or installation locations. CPU
    and CUDA wheels with the same Python sources describe the same settings.
    A running service treats its installation as immutable until restart.
    """
    sources = []
    for name, root in (
        ("localmotion", Path(__file__).resolve().parents[2]),
        ("localmotion-client", Path(localmotion_client.__file__).resolve().parent),
    ):
        digest = sha256()
        for path in sorted(root.rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        sources.append(ComponentSource(name, version(name), digest.hexdigest()))
    return sources[0], sources[1]
