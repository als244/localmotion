"""Summarize fixed-workload Plan searches and render one portable report."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GIB = 1 << 30


def configuration(
    parallelism: dict[str, Any], build: dict[str, Any], order: dict[str, Any]
) -> dict[str, Any]:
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
    summary: dict[str, Any], device_bytes: int, spill_bytes: int, choices: Iterable[str]
) -> dict[str, Any]:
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


class MemorySeries:
    """Collect one sample per configuration and choose each budget's winner once."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self.reference = settings["memory"].get("device_gib")
        self.original = (
            configuration(
                settings["parallelism"], settings["build"], settings["data_ordering"]
            )
            if self.reference is not None
            else None
        )
        self.previous = self.original
        self.variants: list[dict[str, Any]] = []
        self.points: list[dict[str, Any]] = []
        self.series: dict[str, dict[str, Any]] = {}

    def append(
        self, budget: float, rows: list[tuple[dict[str, Any], dict[str, Any] | None]]
    ) -> int | None:
        """Record a budget in ascending order. Return the winning row for export."""
        if not rows or (self.points and budget <= self.points[-1]["budget"]):
            raise ValueError("expected candidates at increasing device budgets")
        # The same configurations may be visited in different orders.
        valid = []
        for index, (config, sample) in enumerate(rows):
            key = json.dumps(config, sort_keys=True)
            curve = self.series.setdefault(key, {"config": config, "samples": []})
            if len(curve["samples"]) != len(self.points):
                raise ValueError(
                    "expected the same distinct candidates at every budget"
                )
            curve["samples"].append(sample)
            if sample is not None:
                valid.append((sample["seconds"], index, key))
        if len(self.series) != len(rows):
            raise ValueError("incomplete candidate grid")
        point: dict[str, Any] = {"budget": budget}
        self.points.append(point)
        if not valid:
            return None
        # Keep identical estimates from looking like a configuration change.
        preferred = self.original if budget == self.reference else self.previous
        fastest = min(seconds for seconds, _, _ in valid)
        ties = [
            (rows[i][0] != preferred, rows[i][0] != self.original, key, i)
            for seconds, i, key in valid
            if seconds == fastest
        ]
        winner = min(ties)[-1]
        config, sample = rows[winner]
        assert sample is not None
        if config not in self.variants:
            self.variants.append(config)
        self.previous = config
        point.update(variant=self.variants.index(config), ties=len(ties), **sample)
        return winner

    def report(
        self, *, title: str, gpu: str, ranks: int, baseline_seconds: float | None
    ) -> dict[str, Any]:
        """Check any reference result before publishing the full chart."""
        limits = self.settings["global_batch"]["limits"]
        if self.reference is not None:
            point = next((p for p in self.points if p["budget"] == self.reference), {})
            if "seconds" not in point or point["seconds"] != baseline_seconds:
                raise ValueError(
                    "the sweep did not reproduce the saved Plan at its budget"
                )
            if self.variants[point["variant"]] != self.original:
                raise ValueError("the original Plan configuration was not reproduced")
        return {
            "title": title,
            "gpu": gpu,
            "ranks": ranks,
            "sequence": limits["max_sequence_length"],
            "tokens": limits["token_capacity"],
            "spill": self.settings["memory"]["spill_gib"],
            "reference": self.reference,
            "candidates": len(self.series),
            "series": list(self.series.values()),
            "variants": self.variants,
            "points": self.points,
        }


def write_report(
    data: dict[str, Any],
    output: Path,
    *,
    related_runs: Iterable[tuple[float, str]] = (),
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
