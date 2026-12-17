"""Compare device budgets and global batches from one Measure export on CPU."""

import argparse
from pathlib import Path

from localmotion import write_memory_report
from localmotion_client import BatchConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--device-gib", type=float, nargs="+", required=True)
    parser.add_argument("--spill-gib", type=float)
    parser.add_argument("--tokens-per-update", type=int, nargs="+")
    parser.add_argument(
        "--output", type=Path, help="Defaults to memory.html beside the measurements"
    )
    parser.add_argument(
        "--plans", type=Path, help="Also save the winning training Plans"
    )
    args = parser.parse_args()

    result = write_memory_report(
        args.measurements,
        args.output or args.measurements.with_name("memory.html"),
        device_gib=args.device_gib,
        spill_gib=args.spill_gib,
        global_batch=[
            BatchConfig(limits={"token_capacity": tokens})
            for tokens in args.tokens_per_update
        ]
        if args.tokens_per_update
        else None,
        plans=args.plans,
    )
    print(f"Open {result.path} to compare predicted performance.")
    for tokens, batch in result.batches.items():
        for budget, plan in batch.plans.items():
            print(f"{tokens:,} tokens, {budget:g} GiB per GPU -> {plan.name}")


if __name__ == "__main__":
    main()
