"""Measure the compiled candidates on the eight training GPUs."""

from job_service import local_client
from settings import PREPARATION

if __name__ == "__main__":
    with local_client() as client:
        client.measure_training(
            PREPARATION / "builds.lm",
            PREPARATION / "measurements.lm",
            progress=True,
        ).result()
