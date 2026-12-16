"""Choose a schedule on CPU and write its predicted timeline."""

import argparse

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import OUTPUT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-gib", type=float, default=20, help="GPU memory budget per rank in GiB"
    )
    args = parser.parse_args()
    plan_training(
        OUTPUT / "measurements.lm",
        OUTPUT / "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": 2097152}),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=args.device_gib, spill_gib=96)]
        ),
        report=OUTPUT / "plans.html",
        save_alternatives=True,
        workers=8,
    )
