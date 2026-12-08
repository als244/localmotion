"""Plan a 256K-token update on CPU and write the plan report."""

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import OUTPUT, RANKS, SEQUENCE_LENGTH

if __name__ == "__main__":
    plan_training(
        OUTPUT / "measurements.lm",
        OUTPUT / "plans.lm",
        global_batch=BatchConfig(
            limits={
                "token_capacity": RANKS * SEQUENCE_LENGTH,
                "max_sequence_length": SEQUENCE_LENGTH,
                "max_sequences": RANKS,
            }
        ),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=50, spill_gib=96)]),
        report=OUTPUT / "plans.html",
        workers=8,
    )
