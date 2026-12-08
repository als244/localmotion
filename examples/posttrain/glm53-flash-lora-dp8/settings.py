"""GLM-5.3-Flash supervised fine-tuning on Della."""

import os
from pathlib import Path

from localmotion_client import LoRA, Model, Objective, Optimizer, TrainingSetup

CHECKPOINT = (
    Path(os.environ.get("GLM_CHECKPOINT", Path.home() / "storage/models/GLM-5.3-Flash"))
    .expanduser()
    .resolve()
)
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PREPARATION = ARTIFACTS / "preperation"
EXECUTION = ARTIFACTS / "execution"
DATA = Path(
    os.environ.get(
        "GLM_SFT_DATA", Path.home() / "storage/training/data/longcite-glm53-flash-32k"
    )
).expanduser()

RANKS = 8
SEQUENCE_LENGTH = 32768
STEPS = 4


def workload():
    return TrainingSetup(
        model=Model.from_pretrained(str(CHECKPOINT), lora=LoRA(rank=32, alpha=32)),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "float32",
                "master_dtype": "float32",
                "opt_state_dtype": "float32",
            },
        ),
    )
