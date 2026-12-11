"""Plan one full sequence per update within the requested memory budgets."""

import argparse

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import DEVICE_GIB, OUTPUT, SEQUENCE_LENGTH, SPILL_GIB

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-gib", type=float, default=DEVICE_GIB, help="GPU memory budget in GiB"
    )
    parser.add_argument(
        "--spill-gib", type=float, default=SPILL_GIB, help="Host spill budget in GiB"
    )
    args = parser.parse_args()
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
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=args.device_gib, spill_gib=args.spill_gib)]
        ),
        report=OUTPUT / "plans.html",
        workers=8,
    )
