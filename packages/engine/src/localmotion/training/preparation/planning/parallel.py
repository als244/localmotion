"""Concurrent variant searches with shared homogeneous-worker results."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.communication.info import CommunicationInfo
from localmotion.diagnostics.progress import Progress, event, phase
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.measurement.apply import apply_measurements
from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.planning.plan import plan_program
from localmotion.training.preparation.artifacts.cost_evidence import transfer_scenario
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    instantiate_program,
)
from localmotion.training.preparation.planning.requests import (
    PlanningRequest,
    planning_requests,
)
from localmotion.training.preparation.planning.reservations import spill_reservations
from localmotion.training.preparation.planning.sharing import (
    measurement_outliers,
    representative_sources,
    representative_use,
)
from localmotion_client import TransferRates
from localmotion_client._records import plain
from localmotion_client.protocol.training import ResolvedTraining

SearchResult = Plan | PlanInfeasibleError | PlanSearchExhaustedError


@lru_cache(maxsize=1)
def _measurements(root: str, key: str) -> tuple[MeasuredProgram, CommunicationInfo]:
    # A process retains at most one immutable capture. Variants of that capture
    # reuse it; large Program trees never cross the multiprocessing pipe.
    directory = Path(root)
    return (
        MeasuredProgram.load(directory / "calibrated" / f"{key}.lm"),
        CommunicationInfo.load(directory / "communication" / f"{key}.lm"),
    )


def _search(
    root: str, settings: dict[str, Any], row: dict[str, Any], reserved: int = 0
) -> dict[str, Any]:
    request = PlanningRequest.from_dict(row)
    source, communication = _measurements(root, request.use.template)
    if settings.get("communication") is not None:
        communication = transfer_scenario(
            communication, TransferRates.from_dict(settings["communication"])
        )
    search = replace(
        SearchOptions.from_dict(settings["search"], "search"),
        workers=settings["threads"],
    )
    ordering = request.ordering
    title = (
        f"Worker {request.rank} · {request.use.kind} · "
        f"{request.use.count} microbatches · "
        f"{ordering.label if ordering is not None else 'Default ordering'}"
    )
    with (
        Progress(lambda line: print(line, flush=True)).activate(),
        phase(title) as outcome,
    ):
        try:
            budgets = MemoryBudgets.from_value(settings["budgets"])
            if reserved > budgets.spill_bytes:
                raise PlanInfeasibleError(
                    f"the run's other operations keep {reserved} bytes of "
                    f"persistent spill; the budget is {budgets.spill_bytes}",
                    kind="spill_reservation",
                    required_bytes=reserved,
                    capacity_bytes=budgets.spill_bytes,
                )
            program = instantiate_program(request.use, source.program)
            plan = plan_program(
                apply_measurements(program, source.measurements),
                memory_budgets=budgets,
                communication_info=communication,
                search_options=search,
                ordering=ordering,
                reserved_spill_bytes=reserved,
            )
        except (PlanInfeasibleError, PlanSearchExhaustedError) as error:
            outcome.rejected = True
            event(str(error))
            return {
                "error": str(error),
                "exhausted": isinstance(error, PlanSearchExhaustedError),
                "kind": getattr(error, "kind", None),
            }
        if plan.simulation_only_reasons:
            raise ValueError("prepared Plan lacks physical admission")
        path = (
            Path(root)
            / "searched"
            / request.use.template
            / f"{request.id}_{budgets.execution_bytes}_{budgets.spill_bytes}.lm"
        )
        plan.save(path)
        return {"path": str(path)}


def parallel_search(
    root: Path,
    inventory: TemplateInventory,
    *,
    sources: Mapping[str, MeasuredProgram] | None = None,
    communication: Mapping[str, CommunicationInfo] | None = None,
    max_processes: int = 8,
    max_plan_attempts: int = 16384,
) -> dict[str, SearchResult]:
    """Search unique variants across all distinct ranks under one CPU budget.

    Equivalent ranks use the same complete measured implementation and Plan.
    Every count/ordering is independently schedulable, including on a single
    GPU. Caller performs source checks and joint family admission. Workers use
    CPU APIs only; archives bound IPC size and preserve results after failures.
    """
    planning = planning_requests(inventory)
    requests = {
        key: PlanningRequest.from_dict(row) for key, row in planning["requests"].items()
    }
    if sources is None:
        sources = {
            key: MeasuredProgram.load(root / "calibrated" / f"{key}.lm")
            for key in inventory.templates
        }
    reservations = spill_reservations(
        requests,
        planning["candidates"],
        planning["descriptions"],
        lambda use: instantiate_program(use, sources[use.template].program),
    )
    if communication is None:
        communication = {
            key: CommunicationInfo.load(root / "communication" / f"{key}.lm")
            for key in inventory.templates
        }
    return search_requests(
        root,
        inventory.layouts.setup.config,
        requests,
        sources,
        communication,
        max_processes=max_processes,
        max_plan_attempts=max_plan_attempts,
        reservations=reservations,
    )


def search_requests(
    root: Path,
    config: ResolvedTraining,
    requests: Mapping[str, PlanningRequest],
    sources: Mapping[str, MeasuredProgram],
    communication: Mapping[str, CommunicationInfo],
    *,
    max_processes: int = 8,
    max_plan_attempts: int = 16384,
    reservations: Mapping[str, int] | None = None,
) -> dict[str, SearchResult]:
    """Run already described requests; no installed workload imports are needed.

    ``reservations`` gives each request's spill reservation (see
    `spill_reservations`); a search shared by several requests takes the
    largest.
    """
    representatives = representative_sources(sources, communication=communication)
    for outlier in measurement_outliers(sources, representatives):
        event(
            f"Measure outlier: worker {outlier.rank} measured "
            f"{outlier.member_seconds * 1e3:.2f} ms vs representative worker "
            f"{outlier.representative_rank} "
            f"({outlier.representative_seconds * 1e3:.2f} ms, "
            f"{(outlier.ratio - 1.0) * 100:.1f}% slower)"
        )
    aliases: dict[str, tuple[str, float, float]] = {}
    unique: dict[tuple[str, float, float], PlanningRequest] = {}
    reserved: dict[tuple[str, float, float], int] = {}
    for key, request in requests.items():
        use = representative_use(request.use, representatives)
        mem = config.worker_memory(request.rank)
        canonical = replace(
            request,
            use=use,
            rank=sources[use.template].program.bindings["preparation_template"][
                "binding"
            ]["logical_rank"],
        )
        search_key = (canonical.id, mem.device_gib, mem.spill_gib)
        aliases[key] = search_key
        unique[search_key] = canonical
        reserved[search_key] = max(
            reserved.get(search_key, 0), (reservations or {}).get(key, 0)
        )
    if len(unique) > max_plan_attempts:
        raise ValueError(
            f"planning expansion exceeds configured limit {max_plan_attempts}"
        )
    if not unique:
        return {}
    if type(max_processes) is not int or max_processes < 1:
        raise ValueError("max_processes must be positive")
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    planning = config.preparation.planning
    # Explicit workers is a total budget, not a multiplier per logical rank.
    budget = min(available, planning.workers or available)
    processes = min(max_processes, len(unique), budget)
    threads = max(1, budget // processes)
    base_settings = plain(
        {
            "search": planning.search,
            "threads": threads,
            "communication": planning.communication,
        }
    )
    event(
        f"CPU planning: {processes} processes x {threads} search threads; "
        f"{len(unique)} unique variants for {len(requests)} worker requests "
        f"({len(requests) - len(unique)} shared)"
    )
    results: dict[tuple[str, float, float], SearchResult] = {}
    with ProcessPoolExecutor(
        max_workers=processes, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(
                _search,
                str(root),
                {
                    **base_settings,
                    "budgets": MemoryBudgets(
                        int(device_gib * (1 << 30)),
                        int(spill_gib * (1 << 30)),
                    ).to_dict(),
                },
                row.to_dict(),
                reserved[(canonical_id, device_gib, spill_gib)],
            ): (canonical_id, device_gib, spill_gib)
            for (canonical_id, device_gib, spill_gib), row in unique.items()
        }
        for completed, future in enumerate(as_completed(futures), 1):
            search_key, result = futures[future], future.result()
            if "path" in result:
                results[search_key] = Plan.load(result["path"])
            elif result["exhausted"]:
                results[search_key] = PlanSearchExhaustedError(result["error"])
            else:
                results[search_key] = PlanInfeasibleError(
                    result["error"], kind=result["kind"]
                )
            event(f"Completed CPU variant searches: {completed}/{len(unique)}")
    return {key: results[canonical] for key, canonical in aliases.items()}
