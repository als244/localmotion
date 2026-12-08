"""Read measurements.lm on CPU and write plans.lm and its plans.html report."""

import argparse
from pathlib import Path

from settings import PREPARATION

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements", type=Path, default=PREPARATION / "measurements.lm"
    )
    parser.add_argument("--tokens-per-update", type=int, default=2097152)
    parser.add_argument(
        "--workers", type=int, default=8, help="CPU search workers (default 8)"
    )
    parser.add_argument(
        "--report-alternatives",
        action="store_true",
        help="Compare recomputation and traversal alternatives in a separate report.",
    )
    args = parser.parse_args()
    output = PREPARATION / "alternatives" if args.report_alternatives else PREPARATION

    plan_training(
        args.measurements,
        output / "plans.lm",
        global_batch=BatchConfig(limits={"token_capacity": args.tokens_per_update}),
        plan_candidates=PlanCandidates(memory=[Memory(device_gib=20, spill_gib=96)]),
        report=output / "plans.html",
        report_alternatives=["recomputation", "data_ordering"]
        if args.report_alternatives
        else (),
        workers=args.workers,
    )
