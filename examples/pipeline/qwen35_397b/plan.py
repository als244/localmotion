"""Select a full-update schedule from measured candidates on CPU."""

import argparse

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import DEVICE_GIB, OUTPUT, SPILL_GIB, TOKENS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    plan_training(
        OUTPUT / "measurements.lm",
        OUTPUT / "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": TOKENS}),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=DEVICE_GIB, spill_gib=SPILL_GIB)]
        ),
        report=OUTPUT / "plans.html",
        workers=args.workers,
    )
