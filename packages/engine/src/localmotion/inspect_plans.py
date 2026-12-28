"""Print a compact CPU summary of the saved training variants."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from localmotion.reporting.memory import GIB, parallel_layout
from localmotion.training.preparation.artifacts.catalog import SavedPlan, load_plans


def _row(plan: SavedPlan) -> tuple[str, ...]:
    settings = plan.settings
    memory = plan.worker_memory
    ranks = len(memory)
    try:
        layout, _ = parallel_layout(settings["parallelism"])
    except (ValueError, KeyError):
        # A custom placement can have more than one group of sharded tensors.
        layout = f"{ranks} ranks"
    seconds = plan.estimated_step_seconds
    tokens = settings["global_batch"]["limits"].get("token_capacity")
    size = settings["build"]["microbatch_size"]
    return (
        ("  " if plan.alternative else "* ") + plan.name,
        layout or "1 GPU",
        f"{size:,} x {settings['microbatch_count']}",
        "—" if seconds is None else f"{seconds:.4f}",
        f"{tokens / ranks / seconds:,.0f}" if tokens and seconds else "—",
        f"{max(r['execution_bytes'] for r in memory) / GIB:.2f}",
        f"{max(r['spill_bytes'] for r in memory) / GIB:.2f}",
    )


def format_plans(
    path_or_plans: str | Path | Mapping[str, SavedPlan] = "plans.lm",
) -> str:
    """Summarize saved plans in a terminal without executing them.

    Parameters
    ----------
    path_or_plans : str, pathlib.Path or mapping, default "plans.lm"
        Training archive or the entries returned by `load_plans`.

    Returns
    -------
    str
        One row per variant. A star marks a primary choice. Times and token
        rates describe the first declared global batch at full capacity.
        Pool sizes are the maxima over workers, in GiB.
    """
    plans = (
        load_plans(path_or_plans)
        if isinstance(path_or_plans, (str, Path))
        else path_or_plans
    )
    rows: list[tuple[str, ...]] = [
        (
            "  Variant",
            "Layout",
            "Microbatch",
            "Step (s)",
            "Tok/s/GPU",
            "Exec GiB",
            "Spill GiB",
        )
    ]
    rows.extend(_row(plan) for plan in plans.values())
    widths = tuple(max(map(len, col)) for col in zip(*rows, strict=True))
    return "\n".join(
        "  ".join(
            value.ljust(width) if i < 2 else value.rjust(width)
            for i, (value, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    )


def main() -> None:
    """Inspect a saved plan archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="?", default="plans.lm")
    print(format_plans(parser.parse_args().plans))


if __name__ == "__main__":
    main()
