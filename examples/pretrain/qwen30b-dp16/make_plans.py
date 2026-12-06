"""Plan one 2M-token update for each measured layout on eight CPU workers."""

from settings import PREPARATION

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

if __name__ == "__main__":
    plan_training(
        PREPARATION / "measurements.lm",
        PREPARATION / "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": 2097152}),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=20, spill_gib=96)]),
        save_alternatives=True,
        workers=8,
        report=PREPARATION / "plans.html",
    )
