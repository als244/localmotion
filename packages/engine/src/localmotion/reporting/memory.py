"""Summarize fixed-workload Plan searches and render one portable report."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from html import escape
from pathlib import Path
from typing import Any

from localmotion.artifacts._values import digest

GIB = 1 << 30


def parallel_layout(parallelism: Mapping[str, Any]) -> tuple[str, int]:
    """Return the human-readable layout and workers per input partition."""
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
    inputs = parallelism.get("inputs")
    context_size = 1
    if inputs and inputs.get("context_parallel"):
        context_size = len(inputs["partitions"]["groups"][0])
        layout = f"CP{context_size} on {layout}"
    return layout, context_size


def configuration(
    parallelism: dict[str, Any], build: dict[str, Any], order: dict[str, Any]
) -> dict[str, Any]:
    """Describe the measured choices in these text-training examples."""
    layout, context_size = parallel_layout(parallelism)
    options = build["build"]
    chunks = (options["chunking"] or {}).get("config", {})
    policy = (options["graph_pair_policy"] or {}).get("config", {})
    return {
        # Visible labels omit e.g. storage thresholds and partition settings.
        # Keep all traversals of the same physical build on one curve.
        "variant_id": digest((parallelism, build)),
        "min_shard_bytes": parallelism.get("default_parameter_storage", {}).get(
            "min_shard_bytes"
        ),
        "layout": layout,
        **({"context_size": context_size} if context_size > 1 else {}),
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
        labels = _display_labels(curve["config"] for curve in self.series.values())
        return {
            "title": title,
            "gpu": gpu,
            "ranks": ranks,
            "sequence": limits["max_sequence_length"],
            "tokens": limits["token_capacity"],
            "spill": self.settings["memory"]["spill_gib"],
            "reference": self.reference,
            "candidates": len(self.series),
            "series": [
                {**row, "config": labels[key]} for key, row in self.series.items()
            ],
            "variants": [labels[json.dumps(v, sort_keys=True)] for v in self.variants],
            "points": self.points,
        }


def _display_labels(configs: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Give different builds with identical short captions distinct names."""
    labels = {}
    groups: dict[tuple[Any, ...], dict[str, int | None]] = {}
    members = {}
    for config in configs:
        key = json.dumps(config, sort_keys=True)
        labels[key] = config.copy()
        caption = tuple(
            config.get(k)
            for k in ("layout", "microbatch", "projection", "moe", "retention")
        )
        choices = groups.setdefault(caption, {})
        choices[config.get("variant_id", "")] = config.get("min_shard_bytes")
        members[key] = choices
    for key, choices in members.items():
        if len(choices) < 2:
            continue
        visible = labels[key]
        id_ = visible["variant_id"]
        floor = choices[id_]
        if floor is not None and len(set(choices.values())) == len(choices):
            size = (
                f"{floor // (1 << 20)} MiB"
                if floor and floor % (1 << 20) == 0
                else f"{floor:,} B"
            )
            suffix = f"minimum shard {size}"
        else:
            suffix = f"build {sorted(choices).index(id_) + 1}"
        visible["layout"] = " · ".join(filter(None, (visible["layout"], suffix)))
    return labels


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
    # One scenario applies to every global batch in this chart.
    first = data["batches"][0] if "batches" in data else data
    unit = "Microbatch sizes are per GPU."
    if any(
        curve["config"].get("context_size", 1) > 1
        for batch in data.get("batches", [data])
        for curve in batch["series"]
    ):
        unit = (
            "With context parallelism, the microbatch size covers the entire "
            "context group. Otherwise it is per GPU. Step time and compute shares "
            "use the slowest rank. Each memory peak is the maximum across ranks "
            "for that pool."
        )
    template = template.replace("__MICROBATCH_UNIT__", unit)
    details = ""
    explanation = "The CPU planner reuses the original task timings and transfer rates."
    source = "All budgets use the same task timings and transfer rates from Measure."
    if scenario := first.get("communication"):
        name = escape(scenario["name"])
        items = "".join(
            f'<p class="note">{escape(line)}</p>'
            for line in first["timing_assumptions"]
        )
        details = (
            f"<details><summary>Timing assumptions · {name}</summary>{items}</details>"
        )
        explanation = "The CPU planner reuses one set of timing assumptions."
        source = "All budgets use the same timing assumptions."
    template = template.replace("__TIMING_EXPLANATION__", explanation).replace(
        "__TIMING_SOURCE__", source
    )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    prefix, suffix = template.split("__MEMORY_DATA__")
    output.write_text(
        prefix.replace("__TIMING_DETAILS__", details) + payload + suffix,
        encoding="utf-8",
    )
