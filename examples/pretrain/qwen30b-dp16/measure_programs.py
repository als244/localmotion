"""Profile both layouts on the two allocated nodes."""

from della.service import job_client
from settings import PREPARATION

if __name__ == "__main__":
    with job_client() as service:
        service.profile_training(
            PREPARATION / "build.lm",
            PREPARATION / "profile.lm",
            progress=True,
        ).result()
