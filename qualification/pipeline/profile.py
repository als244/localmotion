"""Ordinary-allocator GPU measurement, independent of model construction."""

import json
import sys
from pathlib import Path

from mlops.dispatch import deterministic_kernels

from localmotion import Program, apply_profiles, measure_communication, measure_program
from localmotion.orchestration.profiling import profiling_options
from qualification.spill import resolve


def run(directory: Path) -> None:
    settings = json.loads((directory / "settings.json").read_text())
    program = Program.load(directory / "program.lmp")
    timing = {"options": profiling_options(settings)}
    with deterministic_kernels(settings.get("deterministic", False)):
        profiles = measure_program(
            program,
            external_headroom_bytes=settings.get("external_headroom_bytes", 512 << 20),
            **timing,
        )
    profiles.save(directory / "profiles.lmp")
    apply_profiles(program, profiles).save(directory / "profiled.lmp")
    measure_communication(spill=resolve(settings), **timing).save(
        directory / "communication.lmp"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
