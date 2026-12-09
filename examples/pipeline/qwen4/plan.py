"""Plan one full sequence per update within a 24 GiB device budget."""

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import OUTPUT, SEQUENCE_LENGTH

if __name__ == "__main__":
    plan_training(
        OUTPUT / "measurements.lm",
        OUTPUT / "plans.lm",
        global_batch=BatchConfig(
            limits={
                "token_capacity": SEQUENCE_LENGTH,
                "max_sequence_length": SEQUENCE_LENGTH,
                "max_sequences": 1,
            }
        ),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=24, spill_gib=160)]),
        report=OUTPUT / "plans.html",
        workers=8,
    )
