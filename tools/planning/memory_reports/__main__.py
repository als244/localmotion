"""Publish a benchmark Memory page from a measured training workload."""

import argparse
from pathlib import Path

from localmotion import write_memory_report
from localmotion_client import BatchConfig


def grid(gpu: str) -> list[float]:
    """Sample the nominal range for this benchmark hardware."""
    values: list[float] = (
        list(range(4, 33, 2))
        if gpu == "RTX 5090"
        else [8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80]
    )
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Directory with measurements.lm and any reference Plan",
    )
    parser.add_argument("output", type=Path, help="Destination memory.html")
    parser.add_argument("--title", required=True)
    parser.add_argument("--gpu", choices=("RTX 5090", "H100"), required=True)
    parser.add_argument("--extra-gib", type=float, nargs="*", default=[])
    parser.add_argument(
        "--reference-gib",
        type=float,
        help="Use the specified benchmark budget instead of verifying plans.lm",
    )
    parser.add_argument("--tokens-per-update", type=int)
    parser.add_argument("--spill-gib", type=float)
    parser.add_argument(
        "--also-run",
        nargs=2,
        action="append",
        default=[],
        metavar=("GIB", "DIRECTORY"),
        help="Mark another budget and link its sibling report directory (repeatable)",
    )
    args = parser.parse_args()
    if args.output.suffix != ".html":
        parser.error("output must be an HTML file")
    try:
        runs = [(float(b), directory) for b, directory in args.also_run]
    except ValueError:
        parser.error("--also-run expects a numeric GPU budget in GiB")
    extra = args.extra_gib + [b for b, _ in runs]
    if args.reference_gib is not None:
        extra.append(args.reference_gib)
    if any(not 0 < b <= grid(args.gpu)[-1] for b in extra):
        parser.error("extra budgets must be positive and within device capacity")
    write_memory_report(
        args.source / "measurements.lm",
        args.output,
        title=args.title,
        gpu=args.gpu,
        device_gib=sorted(set(grid(args.gpu) + extra)),
        reference_plan=args.source / "plans.lm" if args.reference_gib is None else None,
        reference_gib=args.reference_gib,
        spill_gib=args.spill_gib,
        global_batch=BatchConfig(limits={"token_capacity": args.tokens_per_update})
        if args.tokens_per_update is not None
        else None,
        refine_gib=0.5,
        related_runs=runs,
    )


if __name__ == "__main__":
    main()
