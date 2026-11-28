"""Fail if an exact reused case rebuilds or remeasures in a real GPU phase."""

import runpy
import sys
from pathlib import Path

from localmotion.training.preparation.phases.job import (
    JOB_NAME,
    PreparationJob,
)


def main():
    module, directory = sys.argv[1:]
    config = PreparationJob.load(Path(directory) / JOB_NAME).config
    if config.preparation.reuse:
        import localmotion
        from localmotion.training.preparation.capture import build as capture
        from localmotion.training.preparation.phases import profile

        def forbidden(*args, **kwargs):
            raise AssertionError(
                "exact measurement reuse attempted build or measurement"
            )

        capture.build_template = forbidden
        profile.profile_template = forbidden
        localmotion.measure_communication = forbidden
        localmotion.measure_overlap = forbidden
    sys.argv = [module, directory]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
