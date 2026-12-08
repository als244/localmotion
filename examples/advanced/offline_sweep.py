"""Compare memory budgets and a named transfer scenario with the CPU planner."""

import argparse
from pathlib import Path

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates, TransferRates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", nargs="?", default="measurements.lm")
    parser.add_argument(
        "--output", type=Path, default=Path("runs/offline-sweep/plans.html")
    )
    parser.add_argument("--tokens-per-update", type=int, default=2097152)
    options = parser.parse_args()

    plan_training(
        options.measurement,
        options.output.with_suffix(".lm"),
        global_batch=BatchConfig(limits={"token_capacity": options.tokens_per_update}),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=gib, spill_gib=96) for gib in (12, 16, 24)],
            communication=[
                TransferRates(
                    "host-link", fetch_gib_per_second=24, evict_gib_per_second=21
                ),
            ],
        ),
        report=options.output,
    )
    print(f"Open {options.output} to compare the plans.")


if __name__ == "__main__":
    main()
