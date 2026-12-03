"""Compare all 53 recorded updates with the eight-GPU reference runs."""

import argparse
import json
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean

from reports import save_json
from settings import EXECUTION


def read_run(path):
    rows = json.loads(path.read_text())
    if len(rows) != 53:
        raise ValueError(f"{path} has {len(rows)} updates, expected 53")
    for step, row in enumerate(rows, 1):
        metrics = row["metrics"]
        if (
            row["completed_updates"] != step
            or row["outcome"] != "completed"
            or not row["state_valid"]
            or metrics["tokens.valid_tokens"] != 2097152
            or metrics["balance.valid_tokens"] != 2097152
            or not all(isfinite(v) for v in (row["loss"], *metrics.values()))
        ):
            raise ValueError(f"{path} has an invalid result at update {step}")
    return rows


def compare(paths, tolerance):
    runs = {name: read_run(path) for name, path in paths.items()}
    results = {}
    for (left, a), (right, b) in combinations(runs.items(), 2):
        deltas = {"loss": [], "token_cross_entropy": [], "router_balance": []}
        for x, y in zip(a, b, strict=True):
            if x["optim"] != y["optim"]:
                raise ValueError(
                    f"{left} and {right} used different optimizer settings"
                )
            deltas["loss"].append(abs(x["loss"] - y["loss"]))
            for key, metric in (
                ("token_cross_entropy", "tokens.loss_sum"),
                ("router_balance", "balance.loss_sum"),
            ):
                deltas[key].append(abs(x["metrics"][metric] - y["metrics"][metric]))
        results[f"{left} vs {right}"] = {
            metric: {
                "max_abs": max(values),
                "mean_abs": mean(values),
                "worst_update": values.index(max(values)) + 1,
            }
            for metric, values in deltas.items()
        }
    passed = all(
        row[metric]["max_abs"] <= tolerance
        for row in results.values()
        for metric in ("loss", "token_cross_entropy")
    )
    return {
        "updates": 53,
        "absolute_tolerance": tolerance,
        "passed": passed,
        "pairs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    siblings = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--dp8",
        type=Path,
        default=siblings / "qwen30b/artifacts/execution/results.json",
    )
    parser.add_argument(
        "--ep8",
        type=Path,
        default=siblings / "qwen30b-ep8/artifacts/execution/results.json",
    )
    args = parser.parse_args()
    comparison = compare(
        {
            "dp8": args.dp8,
            "ep8": args.ep8,
            "dp16": EXECUTION / "dp16/results.json",
            "two-replicas": EXECUTION / "two-replicas/results.json",
        },
        tolerance=0.001,
    )
    save_json(EXECUTION / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))
    raise SystemExit(0 if comparison["passed"] else 1)
