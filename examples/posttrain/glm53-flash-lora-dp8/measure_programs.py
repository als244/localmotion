"""Measure the saved DP8 build on one eight-H100 node."""

from job_service import local_client
from settings import PREPARATION

if __name__ == "__main__":
    with local_client() as service:
        service.measure_training(
            PREPARATION / "builds.lm", PREPARATION / "measurements.lm", progress=True
        ).result()
