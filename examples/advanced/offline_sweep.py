"""Compare memory budgets and a named transfer scenario with the CPU planner."""

import argparse
from pathlib import Path

from localmotion import plan_training
from localmotion_client import Memory, PlanCandidates, TransferRates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", default="profile.lm")
    parser.add_argument("--output", type=Path, default=Path("runs/demos/plans.html"))
    options = parser.parse_args()

    plan_training(
        options.profile,
        options.output.with_suffix(".lm"),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=gib, spill_gib=96) for gib in (12, 16, 24)],
            communication=[
                TransferRates("pcie", fetch_gib_per_second=24, evict_gib_per_second=21),
            ],
        ),
        report=options.output,
    )
    print(f"Open {options.output} to compare the plans.")


if __name__ == "__main__":
    main()
