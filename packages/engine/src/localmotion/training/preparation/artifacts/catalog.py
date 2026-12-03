"""Inspect named training Plans on CPU, loading executable details on demand."""

from __future__ import annotations

import zipfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any

from localmotion.artifacts._values import freeze, plain
from localmotion.artifacts.collection import variant_collection
from localmotion.artifacts.plan import Plan
from localmotion.planning.spill import spill_configuration
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.worker.frozen import omits_frozen_parameters
from localmotion.training.worker.initialization import temporary_initialization_names
from localmotion.training.worker.output_frame import (
    prepare_output_frames,
    worker_io_staging,
)
from localmotion.training.worker.trace_files import plan_trace_budget
from localmotion_client.inputs.shapes import PackingSchedule


def _candidate(
    bundle: TrainingBundle, operation: str, batch: int = 0
) -> tuple[Mapping[str, Any], float | None]:
    config = bundle.config
    rows = [
        r
        for r in bundle.metadata["candidates"]
        if r["operation"]["operation"] == operation and r["batch"] == batch
    ]
    if not rows:
        raise KeyError(f"no saved {operation} for global batch {batch}")
    default = next(
        (key for key in config.operations if key.operation == operation), None
    )
    if default is not None:
        rows = [r for r in rows if r["operation"] == default.to_dict()]
    limits = config.batches[batch].limits
    scores = []
    for row in rows:
        schedule = PackingSchedule.from_dict(
            plain(row["layout"]["outputs"]["schedule"])
        )
        capacities = schedule.capacities(config.inputs)
        full = all(value == limits[key] for key, value in capacities.items())
        optim_seconds = max(
            (
                bundle.plans[w["rank"]][w["optimizer"]].timeline.makespan_ns / 1e9
                for w in row["workers"]
                if w["optimizer"] is not None
            ),
            default=0.0,
        )
        seconds = row["duration_seconds"] + optim_seconds
        scores.append((not full, seconds, row["id"], row))
    partial, seconds, _, best = min(scores, key=lambda r: r[:3])
    return best, None if partial else seconds


def describe_bundle(
    bundle: TrainingBundle, prepared: PreparedPlans | None = None
) -> dict[str, Any]:
    """Describe the default operation's complete update and the admitted memory."""
    ops = {r["operation"]["operation"] for r in bundle.metadata["candidates"]}
    operation = next(op for op in ("step", "forward_backward", "forward") if op in ops)
    row, seconds = _candidate(bundle, operation)
    config = bundle.config
    rank_choices = {}
    optimizer_order = "stage_interleaved"
    for worker in row["workers"]:
        plan = bundle.plans[worker["rank"]][worker["main"]]
        optimizer_order = plan.program.bindings.get(
            "optimizer_ordering", "stage_interleaved"
        )
        rank_choices[str(worker["rank"])] = dict(
            Counter(c.option_id for c in plan.selections)
        )
    memory = []
    for value in bundle.metadata["memory"]:
        rank = value["rank"]
        plans = bundle.plans[rank]
        budget = config.worker_memory(rank)
        spill = spill_configuration(
            value["spill_bytes"], int(budget.spill_gib * (1 << 30)), None
        )
        trace = max(
            plan_trace_budget(mode).host_bytes
            for member in plans.values()
            for mode in (member, member._accumulation_plan)
            if mode is not None
        )
        memory.append(
            {
                **{
                    k: value[k]
                    for k in (
                        "rank",
                        "execution_bytes",
                        "spill_bytes",
                        "fixed_slice_bytes",
                    )
                },
                "device_budget_bytes": int(budget.device_gib * (1 << 30)),
                "host_bytes": spill.capacity + trace,
            }
        )
    initialization = {}
    if prepared is not None:
        temporary = {}
        for worker_memory in memory:
            rank = worker_memory["rank"]
            outputs = prepare_output_frames(prepared, rank)
            worker_memory["io_staging_bytes"] = worker_io_staging(
                prepared, rank, outputs
            )
            temporary[str(rank)] = temporary_initialization_names(prepared, rank)
        initialization = {
            "omits_frozen": omits_frozen_parameters(prepared),
            "temporary": temporary,
        }
    return {
        "initialization": initialization,
        "estimated_step_seconds": seconds,
        "settings": {
            "operation": plain(row["operation"]),
            "global_batch": config.batches[row["batch"]].to_dict(),
            "parallelism": config.parallelism.to_dict(),
            "topology": plain(bundle.topology),
            "build": config.preparation.cases[row["case"]].to_dict(),
            "microbatch_count": row["count"],
            "data_ordering": plain(row["ordering"]),
            "optimizer_ordering": optimizer_order,
            "recomputation": rank_choices,
            "memory": config.memory.to_dict(),
        },
        "worker_memory": memory,
        "execution": config.execution.to_dict(),
    }


@dataclass(frozen=True)
class SavedPlan:
    """One selectable distributed training plan.

    Attributes
    ----------
    name : str
        Name used in the report and by the execution client.
    settings : mapping
        Resolved build, communication, memory and schedule choices.
    estimated_step_seconds : float or None
        Predicted duration for a complete update of the first declared global
        batch. None means only smaller geometries were admitted for that batch.
    worker_memory : tuple of mappings
        Device, fixed-slice and spill admission sizes, in bytes, by logical rank.
    alternative : bool
        Whether this entry was saved for explicit replay of a lower-ranked choice.
    """

    name: str
    settings: Mapping[str, Any]
    estimated_step_seconds: float | None
    worker_memory: tuple[Mapping[str, int], ...]
    alternative: bool
    _path: Path = field(repr=False)
    _member: str | None = field(repr=False)
    _loaded: TrainingBundle | None = field(default=None, repr=False, compare=False)

    @cached_property
    def _bundle(self) -> TrainingBundle:
        if self._loaded is not None:
            return self._loaded
        if self._member is None:
            return TrainingBundle.load(self._path)
        with zipfile.ZipFile(self._path) as archive:
            collection = variant_collection(archive, "plans")
            if collection is None:
                raise ValueError("the saved plan collection changed during inspection")
            with collection.open(self._member) as stream:
                collection.verify(self._member, stream)
                stream.seek(0)
                return TrainingBundle.load(stream)

    def for_rank(self, rank: int, *, operation: str = "step", batch: int = 0) -> Plan:
        """Read the executable schedule, selections, timeline and physical layout.

        Parameters
        ----------
        rank : int
            Logical worker rank.
        operation : str, default "step"
            Prepared operation to inspect, such as step, forward or forward_backward.
        batch : int, default 0
            Index of the global batch in the workload.

        Returns
        -------
        Plan
            The rank's selected executable for this operation.
        """
        row, _ = _candidate(self._bundle, operation, batch)
        workers = {w["rank"]: w["main"] for w in row["workers"]}
        return self._bundle.plans[rank][workers[rank]]


def load_plans(path: str | Path = "plans.lm") -> Mapping[str, SavedPlan]:
    """Inspect a saved training plan collection without a GPU or service.

    Parameters
    ----------
    path : str or pathlib.Path, default "plans.lm"
        Local executable training archive.

    Returns
    -------
    mapping of str to SavedPlan
        Named entries with settings and timing estimates. Rank programs are
        decoded on demand. Older training bundles appear under the name "default".
    """
    source = Path(path).resolve()
    bundle = None
    with zipfile.ZipFile(source) as archive:
        collection = variant_collection(archive, "plans")
        if collection is not None:
            rows = collection.manifest["variants"]
        else:
            bundle = TrainingBundle.load(source)
            rows = [
                {"name": "default", "alternative": False, **describe_bundle(bundle)}
            ]
    result = {}
    for row in rows:
        name = row["name"]
        if not isinstance(name, str) or not name or name in result:
            raise ValueError("saved plans require distinct nonempty names")
        entry = SavedPlan(
            name,
            freeze(row["settings"]),
            row["estimated_step_seconds"],
            tuple(freeze(r) for r in row["worker_memory"]),
            row["alternative"],
            source,
            row.get("file"),
            bundle,
        )
        result[name] = entry
    return MappingProxyType(result)
