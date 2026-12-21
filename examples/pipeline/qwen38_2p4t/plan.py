"""Plan a 1M-token LoRA update from both measured layouts on CPU."""

import argparse
from pathlib import Path

from localmotion import plan_training
from localmotion.planning.memory_search import SearchOptions
from localmotion.planning.memory_search.algorithms.pressurefit import (
    PressureFit,
    PressureFitOptions,
)
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import DEVICE_GIB, OUTPUT, SPILL_GIB, TOKENS

# Include policies that minimize transfers. Keeping more layer inputs on the
# GPU can make DP32 fit the host budget even when stall-based choices miss it.
SEARCH = SearchOptions(
    algorithm=PressureFit(
        PressureFitOptions(
            residency_strategies=(
                "headroom-stall",
                "headroom-transfer",
                "tight-stall",
                "tight-transfer",
            )
        )
    )
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device-gib", type=float, default=DEVICE_GIB)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan_training(
        OUTPUT / "measurements.lm",
        args.output / "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": TOKENS}),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=args.device_gib, spill_gib=SPILL_GIB)]
        ),
        report=args.output / "plans.html",
        search=SEARCH,
        workers=args.workers,
    )
