"""Measure the saved build on the eight training GPUs."""

from .service import local_client

if __name__ == "__main__":
    with local_client() as service:
        measurement = service.measure_training(
            "builds.lm", "measurements.lm", progress=True
        ).result()
        print(measurement)
