"""The neutral tree must not need a framework to import.

Producing a LocalMotionProgram -- capture, lowering, compilation, measurement -- is the
frontend's work. Everything from a LocalMotionProgram onwards is neutral, so planning a
saved one must not drag a framework in.

This is checked in a fresh interpreter per case: once any test in this
process has imported torch, `sys.modules` can no longer tell us who asked
for it.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

#: Each must import without a framework appearing in `sys.modules`.
NEUTRAL_MODULES = (
    "localmotion",
    "localmotion.diagnostics",
    "localmotion.errors",
    "localmotion.ir",
    "localmotion.planning.memory_search",
    "localmotion.planning.memory_search.admission",
    "localmotion.planning.plan_store",
    "localmotion.planning.memory_search.program",
    "localmotion.planning.memory_search.selection",
    "localmotion.measurement",
    "localmotion.operator_preparation",
    "localmotion.resources",
    "localmotion.frontend",
    "localmotion.runtime",
    "localmotion.planning",
    "localmotion.reporting",
    "localmotion.runtime.abi",
    "localmotion.runtime.bootstrap",
    "localmotion.runtime.failures",
    "localmotion.simulator",
    "localmotion.step",
    "localmotion.store",
    "localmotion.task",
)

#: `mlops` is a workload package; the neutral tree must not reach for one.
_FRAMEWORKS = ("torch", "mlops")

_PROBE = """
import importlib, sys
importlib.import_module({name!r})
roots = {frameworks!r}
loaded = sorted(
    m for m in sys.modules
    if any(m == r or m.startswith(r + ".") for r in roots)
)
if loaded:
    print(",".join(loaded[:8]))
    raise SystemExit(1)
"""


def _imports_without_torch(module: str) -> tuple[bool, str]:
    completed = subprocess.run(
        [
            sys.executable,
            *(["-S"] if sys.flags.no_site else []),
            "-c",
            _PROBE.format(name=module, frameworks=_FRAMEWORKS),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    detail = completed.stdout.strip() or completed.stderr.strip()
    return completed.returncode == 0, detail


@pytest.mark.parametrize("module", NEUTRAL_MODULES)
def test_neutral_module_imports_without_torch(module: str) -> None:
    clean, detail = _imports_without_torch(module)
    assert clean, f"{module} pulled a framework in: {detail}"


def test_planning_a_saved_program_needs_no_frontend() -> None:
    """The entry point a budget sweep calls, and the worker that calls it.

    The planning-eval worker plans thousands of saved Programs and never
    executes a model. It importing torch would mean paying for a framework
    to read costs that were measured months ago.
    """

    for module in (
        "localmotion.planning.memory_search",
        "tools.planning.evaluation.worker",
    ):
        clean, detail = _imports_without_torch(module)
        assert clean, f"{module} pulled a framework in: {detail}"
