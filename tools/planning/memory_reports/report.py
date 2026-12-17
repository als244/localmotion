"""Summarize fixed-workload Plan searches and render one portable report."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GIB = 1 << 30


def grid(gpu: str, reference: float) -> list[float]:
    """Always include the budget used by the corresponding Plan."""
    values = (
        list(range(4, 33, 2))
        if gpu == "RTX 5090"
        else [8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80]
    )
    return sorted({*values, reference})


def configuration(parallelism: dict, build: dict, order: dict) -> dict:
    """Describe the measured choices in these text-training examples."""
    ranks = parallelism["ranks_per_replica"]
    replicas = parallelism["num_replicas"]
    layout = ""
    if ranks * replicas > 1:
        if replicas > 1:
            layout = f"{replicas} replicas of DP{ranks}"
        elif parallelism["parameter_placements"]:
            placements = parallelism["parameter_placements"].values()
            groups = {p["group"] for p in placements if p["kind"] == "Sharded"}
            if len(groups) != 1:
                raise ValueError("expected one expert group collection")
            (group,) = groups
            members = parallelism["groups"][group]
            width = len(members[0])
            layout = (
                f"EP{width}" if len(members) == 1 else f"{len(members)} x EP{width}"
            )
        else:
            layout = f"DP{ranks}"
    options = build["build"]
    chunks = (options["chunking"] or {}).get("config", {})
    policy = (options["graph_pair_policy"] or {}).get("config", {})
    return {
        "layout": layout,
        "microbatch": build["microbatch_size"],
        "depth": order["depth"],
        "breadth": order["breadth"],
        "retention": policy.get("name", "default"),
        "projection": chunks.get("chunk_size"),
        "moe": chunks.get("expert_chunk_size"),
    }


def observation(
    summary: dict, device_bytes: int, spill_bytes: int, choices: Iterable[str]
) -> dict:
    """Use the same confirmed replay and idle intervals as the Plan report."""
    forms = list(choices)
    idle = summary["idle_percent"]
    replay = summary["recompute_percent"]
    return {
        "seconds": summary["seconds"],
        "effective": None if replay is None else 100 - idle - replay,
        "idle": idle,
        "recompute": replay,
        "mixed": summary["mixed_percent"],
        "unknown": summary["unclassified_percent"],
        "execution": device_bytes / GIB,
        "spill": spill_bytes / GIB,
        "saved": forms.count("save"),
        "groups": len(forms),
    }


def report(
    *,
    title: str,
    gpu: str,
    settings: dict,
    ranks: int,
    baseline_seconds: float,
    results: dict[float, list[tuple[dict, dict | None]]],
) -> dict[str, Any]:
    """Keep every measured configuration alongside the fastest plan per budget."""
    limits = settings["global_batch"]["limits"]
    reference = settings["memory"]["device_gib"]
    original = configuration(
        settings["parallelism"], settings["build"], settings["data_ordering"]
    )
    variants: list[dict] = []
    points = []
    counts = {len(rows) for rows in results.values()}
    if len(counts) != 1 or not all(counts):
        raise ValueError("incomplete candidate grid")
    series = {}
    previous = original
    for budget, rows in sorted(results.items()):
        # Candidate iteration order can change across independent Plan searches.
        for config, sample in rows:
            key = json.dumps(config, sort_keys=True)
            curve = series.setdefault(key, {"config": config, "samples": []})
            if len(curve["samples"]) != len(points):
                raise ValueError(
                    "expected the same distinct candidates at every budget"
                )
            curve["samples"].append(sample)
        valid = [(case, row) for case, row in rows if row is not None]
        if not valid:
            points.append({"budget": budget})
            continue
        fastest = min(row["seconds"] for _, row in valid)
        ties = [(case, row) for case, row in valid if row["seconds"] == fastest]
        # Keep identical estimates from looking like a configuration change.
        preferred = original if budget == reference else previous
        case, winner = min(
            ties,
            key=lambda pair: (
                pair[0] != preferred,
                pair[0] != original,
                json.dumps(pair[0], sort_keys=True),
            ),
        )
        if case not in variants:
            variants.append(case)
        previous = case
        points.append(
            {
                "budget": budget,
                "variant": variants.index(case),
                "ties": len(ties),
                **winner,
            }
        )
    at_reference = next((p for p in points if p["budget"] == reference), {})
    if at_reference.get("seconds") != baseline_seconds:
        raise ValueError("the sweep did not reproduce the saved Plan at its budget")
    if variants[at_reference["variant"]] != original:
        raise ValueError("the original Plan configuration was not reproduced")
    return {
        "title": title,
        "gpu": gpu,
        "ranks": ranks,
        "sequence": limits["max_sequence_length"],
        "tokens": limits["token_capacity"],
        "spill": settings["memory"]["spill_gib"],
        "reference": reference,
        "candidates": counts.pop(),
        "series": list(series.values()),
        "variants": variants,
        "points": points,
    }


def write_report(
    data: dict, output: Path, *, related_runs: Iterable[tuple[float, str]] = ()
) -> None:
    """Link sibling runs while keeping the sweep's original timings."""
    runs = list(related_runs)
    if runs:
        available = {p["budget"] for p in data["points"] if "seconds" in p}
        available.discard(data["reference"])
        for budget, directory in runs:
            if budget not in available:
                raise ValueError("each related budget needs a distinct feasible point")
            available.remove(budget)
            if not re.fullmatch(r"[A-Za-z0-9_-]+", directory):
                raise ValueError("expected a sibling report directory name")
        data = {**data, "related_runs": sorted(runs)}
    template = Path(__file__).with_name("memory.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("__MEMORY_DATA__", payload), encoding="utf-8")
