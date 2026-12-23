"""Sweep one complete training step on CPU, retaining only the requested winners."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from localmotion.artifacts._values import plain
from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.collection import write_variants
from localmotion.artifacts.plan import Plan
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.measurement.apply import apply_measurements
from localmotion.planning._record_cache import sharing_planning_records
from localmotion.planning.memory_search import SearchOptions
from localmotion.planning.plan import plan_program
from localmotion.planning.shared import shared_memory
from localmotion.reporting.bandwidth import timing_assumptions
from localmotion.reporting.memory import (
    GIB,
    MemorySeries,
    configuration,
    observation,
    write_report,
)
from localmotion.reporting.occupancy import occupancy_data
from localmotion.training.components import Registry, load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.catalog import (
    SavedPlan,
    describe_bundle,
    load_plans,
)
from localmotion.training.preparation.artifacts.cost_evidence import scenario_costs
from localmotion.training.preparation.artifacts.receipts import validate_archive
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    TemplateUse,
    instantiate_program,
)
from localmotion.training.preparation.offline.executable import (
    _planning_memory,
    _planning_search,
    case_inventory,
    for_global_batch,
)
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.offline.reconciliation import admit_schedules
from localmotion.training.preparation.offline.sweep import _values
from localmotion.training.preparation.offline.variants import (
    case_settings,
    measured_layouts,
)
from localmotion.training.preparation.planning.records import WorkerPlans
from localmotion.training.preparation.planning.requests import (
    PlanningRequest,
    planning_requests,
)
from localmotion.training.preparation.planning.sharing import (
    representative_sources,
    representative_use,
)
from localmotion.training.preparation.planning.validation import _collectives
from localmotion_client import BatchConfig, Memory, PlanCase, TransferRates
from localmotion_client._records import number


@dataclass(frozen=True)
class MemoryBatch:
    """Sweep results for one global batch.

    Attributes
    ----------
    seconds : mapping of float to float or None
        Predicted seconds per update by device GiB. None means no schedule was found.
    plans : mapping of float to SavedPlan
        Winning executable for each feasible device budget when an output
        archive was requested. Empty for a chart alone.
    """

    seconds: Mapping[float, float | None]
    plans: Mapping[float, SavedPlan]


@dataclass(frozen=True)
class MemoryReport:
    """An offline chart and its optionally saved training Plans.

    Attributes
    ----------
    path : pathlib.Path
        Standalone HTML report.
    batches : mapping of int to MemoryBatch
        Results keyed by global token capacity. For one batch, use
        ``seconds`` and ``plans`` directly on the report.
    """

    path: Path
    batches: Mapping[int, MemoryBatch]

    def _single(self) -> MemoryBatch:
        if len(self.batches) != 1:
            raise ValueError(
                "select report.batches[token_capacity] for multi-batch reports"
            )
        return next(iter(self.batches.values()))

    @property
    def seconds(self) -> Mapping[float, float | None]:
        """Return predicted step seconds by device GiB for a single batch."""
        return self._single().seconds

    @property
    def plans(self) -> Mapping[float, SavedPlan]:
        """Return saved winners by device GiB for a single batch."""
        return self._single().plans


@dataclass(frozen=True)
class _Candidate:
    label: dict[str, Any]
    layout: str
    inputs: PlanningInputs
    key: str
    uses: dict[str, TemplateUse]
    search: SearchOptions
    communication: TransferRates | None = None

    @sharing_planning_records()
    def estimate(
        self, budget: float, spill: float
    ) -> tuple[dict[str, Any], dict[str, Plan]] | None:
        # Keep the exact rank bindings. In particular CP workers can run the
        # same kernels on different rows and still need distinct Programs.
        searched: dict[TemplateUse, Plan] = {}
        plans = {}
        budgets = MemoryBudgets(int(budget * GIB), int(spill * GIB))
        try:
            for key, use in self.uses.items():
                if use not in searched:
                    source = self.inputs.sources[use.template]
                    program = instantiate_program(use, source.program)
                    searched[use] = plan_program(
                        apply_measurements(program, source.measurements),
                        memory_budgets=budgets,
                        communication_info=self.inputs.communication[use.template],
                        search_options=self.search,
                        ordering=self.inputs.requests[key].ordering,
                    )
                plans[key] = searched[use]
            if len(searched) > 1:
                _collectives(
                    {self.inputs.requests[k].rank: WorkerPlans(k, None) for k in plans},
                    self._workers(plans),
                )
            peaks = [shared_memory(plan, {}) for plan in searched.values()]
        except (PlanInfeasibleError, PlanSearchExhaustedError):
            return None
        slowest = max(plans, key=lambda k: plans[k].timeline.makespan_ns)
        plan = plans[slowest]
        sample = observation(
            occupancy_data(plan, rank=self.inputs.requests[slowest].rank)["summary"],
            max(m.execution_bytes for m in peaks),
            max(m.spill_bytes for m in peaks),
            (choice.option_id for choice in plan.selections),
        )
        return sample, plans

    def _workers(self, plans: dict[str, Plan]) -> dict[int, dict[str, Plan]]:
        return {self.inputs.requests[k].rank: {k: plan} for k, plan in plans.items()}

    def save(
        self, plans: dict[str, Plan], memory: Memory, path: Path, registry: Registry
    ) -> dict[str, Any]:
        # Recheck coverage, collectives and joint placement before publishing.
        inputs = self.inputs
        config = _planning_memory(inputs.config, memory)
        inputs, inventory = _checked_inventory(replace(inputs, config=config), registry)
        workers = self._workers(plans)
        family = admit_schedules(inventory, (self.key,), workers)
        bundle = TrainingBundle.from_prepared(family, inputs.sources)
        summary = describe_bundle(bundle, family)
        if (
            summary["estimated_step_seconds"]
            != max(p.timeline.makespan_ns for p in plans.values()) / 1e9
        ):
            raise ValueError("admitted training Plan differs from the selected step")
        bundle.save(path)
        scenario = self.communication.name if self.communication else "measured"
        return {
            "name": f"{scenario}-{memory.device_gib:.15g}g-{memory.spill_gib:.15g}g",
            "alternative": False,
            "layout": self.layout,
            "scenario": scenario,
            "error": None,
            **summary,
            "settings": {
                **case_settings(
                    inputs, PlanCase(memory=memory, communication=self.communication)
                ),
                **summary["settings"],
            },
        }


def _checked_inventory(
    inputs: PlanningInputs, registry: Registry
) -> tuple[PlanningInputs, TemplateInventory]:
    inputs, inventory, _ = case_inventory(inputs, inputs.config, registry)
    if inputs.sources.keys() != inventory.templates.keys():
        raise ValueError(
            "installed workload and measured capture inventory differ. "
            "Use matching workload packages or repeat Build and Measure."
        )
    return inputs, inventory


def _matches(batch: BatchConfig, original: BatchConfig) -> bool:
    return all(original.limits.get(k) == v for k, v in batch.limits.items()) and (
        not batch.typical or batch.typical == original.typical
    )


def _bind(
    inputs: PlanningInputs,
    batch: BatchConfig | None,
    get_registry: Callable[[], Registry],
    *,
    export: bool,
) -> PlanningInputs:
    if len(inputs.config.batches) == 1:
        original = inputs.config.batches[0]
        if batch is None or _matches(batch, original):
            return inputs
    if batch is None:
        raise ValueError(
            "provide global_batch for measurements of unbound microbatches"
        )
    # One full measured round per build already describes the entire update.
    # Reuse its requests for inspection even if the provider has since changed.
    if not export and not inputs.config.batches and inputs.descriptions:
        recorded = next(iter(inputs.descriptions.values())).get("batch")
        if recorded and all(
            d["batch"] == recorded
            and d["capacities"].get("token_capacity")
            == batch.limits.get("token_capacity")
            for d in inputs.descriptions.values()
        ):
            original = BatchConfig(**recorded)
            if _matches(batch, original):
                return replace(
                    inputs, config=replace(inputs.config, batches=(original,))
                )
    # Use Plan's own batch expansion, capture identities and traversal choices.
    registry = get_registry()
    bound = for_global_batch(inputs, batch, registry)
    bound, inventory = _checked_inventory(bound, registry)
    rows = planning_requests(inventory)
    return replace(
        bound,
        requests={k: PlanningRequest.from_dict(v) for k, v in rows["requests"].items()},
        candidates=rows["candidates"],
        descriptions=rows["descriptions"],
    )


def _candidates(layout: str, inputs: PlanningInputs) -> Iterator[_Candidate]:
    representatives = representative_sources(
        inputs.sources, communication=inputs.communication
    )
    config = inputs.config
    ranks = config.parallelism.world_size
    batch = config.batches[0].to_dict()
    # A stable search order makes independent sweeps reproducible on ties.
    search = replace(
        SearchOptions.from_dict(config.preparation.planning.search, "search"), workers=1
    )
    for key, members in inputs.candidates.items():
        desc = inputs.descriptions.get(key)
        if not desc or set(desc["capacities"]) != {"token_capacity"}:
            raise ValueError("expected text step measurements with token_capacity")
        # Exclude smaller schedules that serve short calls in the same archive.
        if desc["capacities"]["token_capacity"] != batch["limits"]["token_capacity"]:
            continue
        requests = [inputs.requests[k] for k in members]
        uses = {
            k: representative_use(inputs.requests[k].use, representatives)
            for k in members
        }
        if (
            {r.rank for r in requests} != set(range(ranks))
            or len(requests) != ranks
            or any(r.ordering != requests[0].ordering for r in requests)
        ):
            raise ValueError("expected one step per rank with a common traversal")
        order = requests[0].ordering
        if order is None or any(
            use.kind != "step" or order.depth * order.breadth != use.count
            for use in uses.values()
        ):
            raise ValueError("inconsistent step traversal")
        label = configuration(
            config.parallelism.to_dict(), desc["build"], order.to_dict()
        )
        yield _Candidate(label, layout, inputs, key, uses, search)


def _evaluate(
    cases: list[_Candidate], budget: float, spill: float, *, save: bool
) -> tuple[
    list[tuple[dict[str, Any], dict[str, Any] | None]], dict[int, dict[str, Plan]]
]:
    """Retain only potential winners until the previous budget breaks any tie."""
    rows = []
    best: dict[int, dict[str, Plan]] = {}
    fastest = float("inf")
    for i, case in enumerate(cases):
        result = case.estimate(budget, spill)
        rows.append((case.label, result[0] if result else None))
        if result and save:
            sample, plan = result
            if sample["seconds"] < fastest:
                best.clear()
                fastest = sample["seconds"]
            if sample["seconds"] == fastest:
                best[i] = plan
    return rows, best


def _sweep(
    cases: list[_Candidate],
    series: MemorySeries,
    budgets: list[float],
    refine: float | None,
    *,
    root: Path,
    exporter: Registry | None,
    saved: list[dict[str, Any]],
    multi: bool,
) -> None:
    spill = series.settings["memory"]["spill_gib"]
    low = 0.0
    for budget in budgets:
        pending = {budget: _evaluate(cases, budget, spill, save=exporter is not None)}
        # Refine only the first no-plan/plan interval. Never skip later
        # budgets or assume estimates are monotone.
        high = budget
        while refine and not series.variants and high - low > refine:
            if not any(row for _, row in pending[high][0]):
                break
            mid = (low + high) / 2
            if not low < mid < high:
                break
            pending[mid] = _evaluate(cases, mid, spill, save=exporter is not None)
            if any(row for _, row in pending[mid][0]):
                high = mid
            else:
                low = mid
        for point, (rows, best) in sorted(pending.items()):
            winner = series.append(point, rows)
            if winner is not None and exporter is not None:
                output = root / "variants" / f"{len(saved)}.lm"
                entry = cases[winner].save(
                    best[winner], Memory(point, spill), output, exporter
                )
                if multi:
                    # Never auto-select a different update by comparing raw step times.
                    tokens = series.settings["global_batch"]["limits"]["token_capacity"]
                    entry["name"] = f"{entry['name']}-{tokens}tokens"
                    entry["alternative"] = True
                series.points[-1]["plan"] = entry["name"]
                saved.append(entry)
        low = budget


def _targets(
    batch: BatchConfig | Sequence[BatchConfig] | None,
) -> tuple[BatchConfig | None, ...]:
    if batch is None:
        return (None,)
    targets = (batch,) if isinstance(batch, BatchConfig) else batch
    if not isinstance(targets, (list, tuple)) or not 1 <= len(targets) <= 4096:
        raise ValueError(
            "global_batch requires a BatchConfig or a nonempty list of options"
        )
    seen = set()
    for target in targets:
        if not isinstance(target, BatchConfig):
            raise TypeError("global_batch must contain BatchConfig records")
        capacity = target.limits.get("token_capacity")
        if type(capacity) is not int or capacity <= 0 or capacity in seen:
            raise ValueError(
                "global_batch needs distinct positive token_capacity values"
            )
        seen.add(capacity)
    return tuple(targets)


def _batch_cases(
    layouts: list[tuple[str, PlanningInputs]],
    target: BatchConfig | None,
    settings: dict[str, Any],
    get_registry: Callable[[], Registry],
    *,
    export: bool,
) -> list[_Candidate]:
    cases: list[_Candidate] = []
    for layout, inputs in layouts:
        try:
            bound = _bind(inputs, target, get_registry, export=export)
        except PlanInfeasibleError:
            if layout == "default":
                raise
            continue
        batch = bound.config.batches[0].to_dict()
        if not {"token_capacity", "max_sequence_length"} <= batch["limits"].keys():
            raise ValueError(
                "expected a text batch with token_capacity and max_sequence_length"
            )
        if batch != settings.setdefault("global_batch", batch):
            raise ValueError("global_batch differs across layouts or reference")
        cases.extend(_candidates(layout, bound))
    if not cases:
        raise ValueError("no full-update candidates for the requested batch")
    return cases


def write_memory_report(
    measurements: str | Path = "measurements.lm",
    destination: str | Path = "memory.html",
    *,
    device_gib: float | Sequence[float],
    spill_gib: float | None = None,
    communication: TransferRates | None = None,
    search: SearchOptions | None = None,
    global_batch: BatchConfig | Sequence[BatchConfig] | None = None,
    plans: str | Path | None = None,
    reference_plan: str | Path | None = None,
    reference_gib: float | None = None,
    title: str = "Device memory sweep",
    gpu: str = "GPU",
    refine_gib: float | None = None,
    related_runs: Sequence[tuple[float, str]] | None = None,
    packages: Sequence[str] = ("localmotion-workloads",),
) -> MemoryReport:
    """Compare complete training steps at several device budgets on CPU.

    The chart reuses recorded timings unless overridden. It compares
    all measured builds, parallel layouts and microbatch traversals for the same
    text update. Each layout must have one step per rank with a common traversal.
    Time and compute fractions describe the slowest rank. Memory peaks are
    the maximum across ranks for each pool.
    No GPU, checkpoint, service, prior Plan or execution trace is required.

    Parameters
    ----------
    measurements : str or pathlib.Path
        Single-layout or grouped measurement archive.
    destination : str or pathlib.Path
        HTML output path. Parent directories are created.
    device_gib : float or sequence of float
        Positive per-rank GPU budgets. Each point gets an independent search.
    spill_gib : float, optional
        Fixed host budget per rank. Defaults to the reference Plan or the common
        recorded budget. Specify it explicitly to change the allocation.
    communication : TransferRates, optional
        Apply the same named timing assumptions as a PlanCase to every budget.
        A reference Plan supplies its scenario by default and must match
        any explicit choice.
    search : SearchOptions, optional
        Use the same search choices as `localmotion.plan_training` across all
        layouts and budgets. Defaults to the recorded search. The chart
        evaluates each search with one worker for reproducible tie breaking.
    global_batch : BatchConfig or sequence of BatchConfig, optional
        Required for microbatch measurements unless a reference supplies it.
        Use the update-wide token capacity as in `localmotion.plan_training`.
        Pass distinct token capacities to compare global batches in one chart.
    plans : str or pathlib.Path, optional
        Write a validated executable bundle of the feasible winners. Use
        the returned Plan names to select a budget when starting training.
        Multi-batch archives require explicit selection by name.
    reference_plan : str or pathlib.Path, optional
        Include the budget of a saved Plan and verify its winning configuration
        and predicted step time. This archive must have one primary Plan.
    reference_gib : float, optional
        Highlight a budget without requiring the current estimates to match a
        historical Plan. Use this or ``reference_plan``, never both.
    title : str
        Heading for the chart.
    gpu : str
        Display label for the measured GPU. Does not affect the search.
    refine_gib : float, optional
        Bisect the interval below the first sampled fit down to this width.
    related_runs : sequence of (float, str), optional
        For publishing benchmarks with a reference Plan, link the adjacent
        Plan and Runtime pages and any additional (budget, sibling folder)
        pairs. Omit to produce a self-contained chart without report links.
    packages : sequence of str
        Installed workload distributions used to expand microbatch measurements
        or validate executable Plans.

    Returns
    -------
    MemoryReport
        Report path and results by global token capacity, then device GiB.
    """
    source, output = Path(measurements).resolve(), Path(destination).resolve()
    paths = [source, output]
    archive = None if plans is None else Path(plans).resolve()
    if archive is not None:
        paths.append(archive)
    if reference_plan is not None:
        paths.append(Path(reference_plan).resolve())
    if len(set(paths)) != len(paths):
        raise ValueError(
            "measurements, HTML, Plans and reference must have distinct paths"
        )
    if output.suffix.lower() != ".html":
        raise ValueError("destination must be an HTML file")
    budgets = set(_values(device_gib, 0, "device_gib"))
    for key, gib in (("spill_gib", spill_gib), ("refine_gib", refine_gib)):
        if gib is not None:
            number(gib, key, minimum=1 / GIB)
    if not isinstance(gpu, str) or not isinstance(title, str):
        raise TypeError("gpu and title must be display strings")
    if communication is not None and not isinstance(communication, TransferRates):
        raise TypeError("communication must be TransferRates")
    if search is not None and not isinstance(search, SearchOptions):
        raise TypeError("search must be SearchOptions")
    settings: dict[str, Any] = {"memory": {}}
    ranks = seconds = None
    if reference_plan is not None:
        primary = [p for p in load_plans(reference_plan).values() if not p.alternative]
        if len(primary) != 1 or primary[0].estimated_step_seconds is None:
            raise ValueError("reference_plan must have one primary full update")
        baseline = primary[0]
        ranks = len(baseline.worker_memory)
        seconds = baseline.estimated_step_seconds
        settings = plain(baseline.settings)
        scenario = settings.get("communication")
        reference = TransferRates.from_dict(scenario) if scenario is not None else None
        if communication is not None and communication != reference:
            raise ValueError("communication differs from reference_plan")
        communication = reference
        budgets.add(settings["memory"]["device_gib"])
        if spill_gib is not None and spill_gib != settings["memory"]["spill_gib"]:
            raise ValueError("spill_gib differs from reference_plan")
        spill_gib = settings["memory"]["spill_gib"]
        if global_batch is None:
            global_batch = BatchConfig(**settings["global_batch"])
        del primary, baseline
    targets = _targets(global_batch)
    multi = len(targets) > 1
    if multi and related_runs is not None:
        raise ValueError("related_runs links require a single global batch")
    reference_tokens = (
        settings.get("global_batch", {}).get("limits", {}).get("token_capacity")
    )
    if reference_plan is not None and reference_tokens not in {
        t.limits["token_capacity"] for t in targets if t is not None
    }:
        raise ValueError("global_batch differs from reference_plan")
    if reference_gib is not None:
        if reference_plan is not None:
            raise ValueError("choose only one of reference_gib and reference_plan")
        budgets.add(reference_gib)
    if related_runs is not None:
        if reference_plan is None and reference_gib is None:
            raise ValueError("related_runs requires reference_plan or reference_gib")
        budgets.update(b for b, _ in related_runs)
    for budget in budgets:
        number(budget, "device_gib", minimum=1 / GIB)
    if archive is not None:
        archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent if archive else None) as tmp:
        root = Path(tmp)

        @cache
        def registry() -> Registry:
            return load_registry(packages)

        layouts = list(measured_layouts(source, root / "variant.lm"))
        if search is not None:
            layouts = [
                (label, replace(inputs, config=_planning_search(inputs.config, search)))
                for label, inputs in layouts
            ]
        if communication is not None:
            layouts = [
                (
                    label,
                    replace(
                        inputs,
                        communication=scenario_costs(
                            inputs.communication, communication
                        ),
                    ),
                )
                for label, inputs in layouts
            ]
        for _, inputs in layouts:
            config = inputs.config
            if ranks is None:
                ranks = config.parallelism.world_size
            if ranks != config.parallelism.world_size:
                raise ValueError("rank counts differ across layouts or reference")
            if len(config.operations) != 1 or config.operations[0].operation != "step":
                raise ValueError(
                    "the memory chart requires a single complete step operation"
                )
            operation = config.operations[0].to_dict()
            if operation != settings.setdefault("operation", operation):
                raise ValueError("operation differs across layouts or reference")
            host = (
                spill_gib
                if spill_gib is not None
                else config.worker_memory(0).spill_gib
            )
            number(host, "spill_gib", minimum=1 / GIB)
            if settings["memory"].setdefault("spill_gib", host) != host or (
                spill_gib is None
                and any(config.worker_memory(r).spill_gib != host for r in range(ranks))
            ):
                raise ValueError("recorded host budgets differ, provide spill_gib")
        if ranks is None:
            raise ValueError("expected at least one measured layout")
        if archive:
            (root / "variants").mkdir()
        saved: list[dict[str, Any]] = []
        charts = []
        for target in targets:
            verify = (
                target is not None
                and target.limits["token_capacity"] == reference_tokens
            )
            spec = (
                settings
                if verify
                else {"memory": {"spill_gib": settings["memory"]["spill_gib"]}}
            )
            cases = _batch_cases(
                layouts, target, spec, registry, export=archive is not None
            )
            if communication is not None:
                cases = [replace(case, communication=communication) for case in cases]
            series = MemorySeries(spec)
            _sweep(
                cases,
                series,
                sorted(budgets),
                refine_gib,
                root=root,
                exporter=registry() if archive else None,
                saved=saved,
                multi=multi,
            )
            chart = series.report(
                title=title,
                gpu=gpu,
                ranks=ranks,
                baseline_seconds=seconds if verify else None,
            )
            if communication is not None:
                chart["communication"] = communication.to_dict()
                chart["timing_assumptions"] = timing_assumptions(chart["communication"])
            if reference_gib is not None:
                chart["reference"] = reference_gib
                chart["highlight_only"] = True
            if related_runs is None:
                chart["standalone"] = True
            charts.append(chart)
        if archive is not None:
            if not saved:
                raise PlanInfeasibleError(
                    "no feasible winners to save", kind="training_variants"
                )
            staged = root / "plans.lm"
            write_variants(staged, "plans", root, saved)
            validate_archive(staged, registry())
        write_report(
            {"batches": charts} if multi else charts[0],
            output,
            related_runs=related_runs or (),
        )
        entries: Mapping[str, SavedPlan] = {}
        if archive is not None:
            staged.replace(archive)
            entries = load_plans(archive)
    results = {
        chart["tokens"]: MemoryBatch(
            MappingProxyType({p["budget"]: p.get("seconds") for p in chart["points"]}),
            MappingProxyType(
                {
                    p["budget"]: entries[p["plan"]]
                    for p in chart["points"]
                    if "plan" in p
                }
            ),
        )
        for chart in charts
    }
    return MemoryReport(output, MappingProxyType(results))
