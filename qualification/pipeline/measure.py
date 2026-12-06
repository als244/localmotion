"""Ordinary-allocator GPU measurement, independent of model construction."""

import json
import sys
from pathlib import Path

from mlops.dispatch import deterministic_kernels

from localmotion import (
    Program,
    apply_measurements,
    measure_communication,
    measure_computation,
)
from localmotion.orchestration.measurement import measurement_options
from qualification.spill import resolve


def run(directory: Path) -> None:
    settings = json.loads((directory / "settings.json").read_text())
    program = Program.load(directory / "program.lm")
    timing = {"options": measurement_options(settings)}
    with deterministic_kernels(settings.get("deterministic", False)):
        measurements = measure_computation(
            program,
            external_headroom_bytes=settings.get("external_headroom_bytes", 512 << 20),
            **timing,
        )
    measurements.save(directory / "measurements.lm")
    apply_measurements(program, measurements).save(directory / "measured.lm")
    measure_communication(spill=resolve(settings), **timing).save(
        directory / "communication.lm"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
