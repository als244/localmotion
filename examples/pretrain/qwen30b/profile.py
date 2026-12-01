"""Measure the saved build on the eight training GPUs."""

from .service import local_client

if __name__ == "__main__":
    with local_client() as service:
        service.profile_training("build.lm", "profile.lm", progress=True).result()
