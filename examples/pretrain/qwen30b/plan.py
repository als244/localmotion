"""Choose a schedule on CPU and write its predicted timeline."""

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

if __name__ == "__main__":
    plan_training(
        "measurements.lm",
        "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": 2097152}),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=20, spill_gib=96)]),
        report="plans.html",
        workers=8,
    )
