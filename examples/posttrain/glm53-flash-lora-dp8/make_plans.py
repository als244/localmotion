"""Plan a 256K-token update on CPU and write the plan report."""

from settings import PREPARATION, RANKS, SEQUENCE_LENGTH

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

if __name__ == "__main__":
    plan_training(
        PREPARATION / "measurements.lm",
        PREPARATION / "plans.lm",
        global_batch=BatchConfig(
            limits={
                "token_capacity": RANKS * SEQUENCE_LENGTH,
                "max_sequence_length": SEQUENCE_LENGTH,
                "max_sequences": RANKS,
            }
        ),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=77, spill_gib=96)]),
        report=PREPARATION / "plans.html",
        workers=8,
    )
