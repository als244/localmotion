"""Atomic content-addressed on-disk cache for unfinalized template ``Program``s.

Reusing unfinalized ``Program`` artifacts skips repeated ``torch.export``,
stage differentiation, optimizer capture, and Inductor compilation across runs
with matching model/engine/workload sources, numerical contracts, and target
hardware setup. GPU kernel finalization still runs in ``measurement``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from torch._inductor import config as inductor_config

from localmotion.artifacts._values import plain
from localmotion.artifacts.device import require_compiled_device
from localmotion.artifacts.program import Program, is_finalized
from localmotion.build.compilation.api import _BUILD_VERSION
from localmotion.build.compilation.cache import build_cache_dir
from localmotion.pytorch.accelerator import resolve_device
from localmotion.pytorch.numerics import (
    capture_numerical_settings,
    program_numerical_contracts,
    validate_numerical_settings,
)
from localmotion.pytorch.toolchain import build_setup
from localmotion.training.preparation.capture.allocation_coverage import (
    validate_allocation_coverage,
)
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    validate_template,
)
from localmotion_client.parallelism.spec import saved_parallelism

_TEMPLATE_CACHE_FORMAT = 1


def template_cache_dir() -> Path | None:
    """Return the persistent unfinalized template cache directory, or ``None``."""
    base = build_cache_dir()
    if base is None:
        return None
    return base / "templates"


def template_cache_key(
    inventory: TemplateInventory,
    template_id: str,
    *,
    target: str = "cuda",
    rank_map: Mapping[int, int] | None = None,
) -> str:
    """Compute a strict content-addressed key for an unfinalized template Program."""
    setup = inventory.layouts.setup
    config = setup.config
    template = inventory.templates[template_id]
    device = resolve_device(target)
    payload: dict[str, Any] = {
        "format": _TEMPLATE_CACHE_FORMAT,
        "build_version": _BUILD_VERSION,
        "template": template.signature(),
        "model": config.model.to_dict(),
        "objective": config.objective.to_dict(),
        "optimizer": None if config.optimizer is None else config.optimizer.to_dict(),
        "parallelism": saved_parallelism(config.parallelism),
        "engine_source": config.engine_source.to_dict(),
        "client_source": config.client_source.to_dict(),
        "component_sources": {
            name: source.to_dict() for name, source in config.component_sources.items()
        },
        "policy_sources": {
            name: source.to_dict() for name, source in config.policy_sources.items()
        },
        "preparation_source": config.preparation.source.to_dict(),
        "numerical_settings": capture_numerical_settings(),
        "emulate_precision_casts": bool(inductor_config.emulate_precision_casts),
        "target_setup": build_setup(device),
        "device_index": device.index,
        "rank_map": (
            None
            if rank_map is None
            else sorted((int(k), int(v)) for k, v in rank_map.items())
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _entry_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.lm"


def load_cached_template_program(
    key: str,
    inventory: TemplateInventory,
    template_id: str,
    *,
    target: str = "cuda",
) -> Program | None:
    """Load and strictly validate a cached unfinalized template ``Program``."""
    root = template_cache_dir()
    if root is None:
        return None
    path = _entry_path(root, key)
    if not path.is_file():
        return None
    template = inventory.templates[template_id]
    device = resolve_device(target)
    assert device.index is not None
    try:
        program = Program.load(path)
        if is_finalized(program):
            return None
        validate_template(template, program)
        validate_allocation_coverage(template, program)
        require_compiled_device(program, device.index)
        if plain(program.setup) != build_setup(device):
            return None
        validate_numerical_settings(program_numerical_contracts(program))
    except Exception:
        return None
    return program


def save_cached_template_program(key: str, program: Program) -> None:
    """Atomically persist an unfinalized template ``Program``."""
    root = template_cache_dir()
    if root is None or is_finalized(program):
        return
    path = _entry_path(root, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    tmp = path.parent / (
        f".tmp-{key[:12]}-{os.getpid()}-{threading.get_ident()}"
        f"-{uuid.uuid4().hex[:8]}.lm"
    )
    try:
        program.save(tmp)
        os.replace(tmp, path)
    except OSError:
        with suppress(OSError):
            tmp.unlink()
