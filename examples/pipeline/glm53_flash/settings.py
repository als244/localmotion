"""GLM-5.3-Flash supervised fine-tuning on LongCite."""

import os
from pathlib import Path

from localmotion_client import LoRA, Model, Objective, Optimizer, TrainingSetup

CHECKPOINT = (
    Path(os.environ.get("GLM_CHECKPOINT", "models/GLM-5.3-Flash"))
    .expanduser()
    .absolute()
)
TOKENIZER = Path(os.environ.get("GLM_TOKENIZER", CHECKPOINT)).expanduser()
DATA = Path(
    os.environ.get("GLM_SFT_DATA", "data/longcite-glm53-flash-32k-424")
).expanduser()
OUTPUT = Path(os.environ.get("LOCALMOTION_OUTPUT", "runs/glm53-flash"))

RANKS = 8
SEQUENCE_LENGTH = 32768
TRACE_STEP = 51
PROFILER_STEPS = 2
STEPS = TRACE_STEP + PROFILER_STEPS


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
