"""Measure the saved builds on the training workers."""

import os

from localmotion_client import ServiceClient

from .settings import OUTPUT

if __name__ == "__main__":
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        service.measure_training(
            OUTPUT / "builds.lm", OUTPUT / "measurements.lm", progress=True
        ).result()
