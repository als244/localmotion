"""CPU planning from the original measured Programs for an independent allocation."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from localmotion.libraries import verify_libraries
from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.training.components import Registry, load_registry
from localmotion.training.preparation.artifacts.cost_evidence import scenario_costs
from localmotion.training.preparation.capture.failures import prune_failed_templates
from localmotion.training.preparation.capture.templates import (
    TemplateInventory,
    capture_inventory,
)
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.configuration.resolution import (
    planning_search_options,
)
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.planning.alternatives import ScheduleAlternatives
from localmotion.training.preparation.planning.family import plan_family
from localmotion.training.preparation.planning.records import (
    PlanRejection,
    PreparedPlans,
)
from localmotion.training.preparation.setup import resolve_plan_setup
from localmotion_client._records import mapping
from localmotion_client.config import BatchConfig, Memory, PlanCandidates, PlanCase
from localmotion_client.config.preparation import PlanningOptions
from localmotion_client.protocol.preparation import ResolvedPreparation
from localmotion_client.protocol.training import ResolvedTraining, map_phase_settings


def plan_training(
    measurements: str | Path = "measurements.lm",
    destination: str | Path = "plans.lm",
    *,
    global_batch: BatchConfig | Sequence[BatchConfig] | None = None,
    report: str | Path | None = None,
    plan_candidates: PlanCandidates | None = None,
    save_alternatives: bool = False,
    report_alternatives: Sequence[str] = (),
    search: SearchOptions | None = None,
    workers: int | None = None,
    packages: Sequence[str] = ("localmotion-workloads",),
) -> Path:
    """Plan on CPU and save a self-contained executable training bundle.

    Uses the original measured Programs and communication costs. The installed
    component packages must reproduce the recorded settings and capture layouts.
    Pretrained metadata is already pinned. The planning host needs no checkpoint
    files or Hub access. The training service verifies the weights at startup.
    Compatible source revisions can plan from the same measurements. A subsequent
    training service checks the installed contracts and the available allocation.
    Services can reuse schedule validation from planning on the same deployment.

    Parameters
    ----------
    measurements : str or pathlib.Path, default "measurements.lm"
        Original measurement export from `PreparationHandle.export`, such
        as ``measurements.lm``. The file uses the standard ZIP container format.
    destination : str or pathlib.Path, default "plans.lm"
        Output file for the executable Plans, usually ``plans.lm``.
    global_batch : BatchConfig or sequence of BatchConfig, optional
        Update-wide capacities across all input partitions. Plan derives the
        microbatch counts from measured shapes. Omitted record limits use the
        capacity shared by all full-update shapes. Older measurements can use
        their originally declared batch when this argument is omitted.
    report : str or pathlib.Path, optional
        Output HTML file with the simulated schedules of all ranks,
        conventionally ``plans.html``. Pass a path to generate the report.
    plan_candidates : PlanCandidates, optional
        Budgets, transfer rates, optimizer orders and search choices to compare.
        Supply explicit cases to evaluate only those combinations.
    save_alternatives : bool, default False
        Save verified lower-ranked schedules for explicit replay by name.
    report_alternatives : sequence of str, optional
        Show additional timings and schedules for "recomputation" or "data_ordering".
    search : SearchOptions, optional
        Search algorithm and options for this CPU planning run.
    workers : int, optional
        CPU search workers for this allocation. Defaults to the measured
        setup's explicit setting or eight workers. Zero selects automatic parallelism.
    packages : sequence of str, optional
        Installed workload distributions that supplied the measured setup.

    Returns
    -------
    pathlib.Path
        Path to the saved bundle, ready for upload to a new service.
    """
    destination = Path(destination).resolve()
    report_path = None if report is None else Path(report).resolve()
    paths = [Path(measurements).resolve(), destination]
    if report_path is not None:
        paths.append(report_path)
    if len(set(paths)) != len(paths):
        raise ValueError("measurements, Plans and report must have distinct paths")
    from localmotion.training.preparation.offline.variants import plan_variants

    verify_libraries()
    return plan_variants(
        paths[0],
        destination,
        report_path,
        plan_candidates,
        global_batch=global_batch,
        save_alternatives=save_alternatives,
        report_alternatives=report_alternatives,
        workers=workers,
        search=search,
        registry=load_registry(packages),
    )


def plan_case(
    inputs: PlanningInputs,
    case: PlanCase,
    *,
    workers: int | None,
    search: SearchOptions | None,
    registry: Registry,
    alternatives: ScheduleAlternatives | None = None,
) -> PreparedPlans:
    config = inputs.config
    if case.memory is not None:
        config = _planning_memory(config, case.memory)
    recompute_fractions = case.recompute_fractions
    tail_save_counts = case.tail_save_counts
    if workers is None:
        if search is not None:
            workers = search.workers
        elif config.preparation.origins.get("planning.workers") == "engine_default":
            workers = 8
    choices = PlanningOptions(
        recompute_fractions=recompute_fractions, tail_save_counts=tail_save_counts
    )
    change_search = (
        search is not None
        or recompute_fractions is not None
        or tail_save_counts is not None
    )
    if search is not None:
        search = planning_search_options(search, choices)
    if change_search:
        config = _planning_search(config, search, choices)
    inputs, inventory, rejected = case_inventory(inputs, config, registry)
    communication = scenario_costs(inputs.communication, case.communication)
    return plan_family(
        inventory,
        inputs.sources,
        communication,
        prior_rejections=rejected,
        search_workers=workers,
        search_options=search,
        optimizer_ordering=case.optimizer_ordering,
        data_orderings=case.data_orderings,
        alternatives=alternatives,
    )


def _planning_search(
    config: ResolvedTraining,
    search: SearchOptions | None,
    choices: PlanningOptions | None = None,
) -> ResolvedTraining:
    """Use the same explicit search for all shared and per-worker settings."""

    def options(phase: ResolvedPreparation) -> ResolvedPreparation:
        assert phase.planning.search is not None
        configured = search or planning_search_options(
            SearchOptions.from_dict(phase.planning.search, "planning.search"),
            choices or PlanningOptions(),
        )
        return replace(
            phase,
            planning=replace(
                phase.planning,
                search=mapping(configured.to_dict(), "planning.search"),
            ),
            origins={**phase.origins, "planning.search": "explicit"},
        )

    return map_phase_settings(config, options)


def case_inventory(
    inputs: PlanningInputs, config: ResolvedTraining, registry: Registry
) -> tuple[PlanningInputs, TemplateInventory, tuple[PlanRejection, ...]]:
    """Limit evidence and recorded failures to the requested batch's templates."""
    setup = resolve_plan_setup(registry, config, check_weights=False)
    original = capture_inventory(prepare_layouts(setup))
    if setup.capture_setup is not None:
        # A smaller update may exclude some measured shapes entirely.
        required = original.templates.keys()
        inputs = replace(
            inputs,
            sources={k: v for k, v in inputs.sources.items() if k in required},
            communication={
                k: v for k, v in inputs.communication.items() if k in required
            },
            failures={k: v for k, v in inputs.failures.items() if k in required},
        )
    inventory, rejected = prune_failed_templates(original, inputs.failures)
    return inputs, inventory, rejected


def for_global_batch(
    inputs: PlanningInputs,
    global_batch: BatchConfig | Sequence[BatchConfig] | None,
    registry: Registry,
) -> PlanningInputs:
    config = inputs.config
    if global_batch is None:
        if not config.batches:
            raise ValueError(
                "plan_training requires global_batch for this microbatch measurement"
            )
        return inputs
    captured = resolve_plan_setup(registry, config, check_weights=False)
    return replace(inputs, config=captured.with_global_batch(global_batch))


def _planning_memory(config: ResolvedTraining, budget: Memory) -> ResolvedTraining:
    def override(measured: Memory) -> Memory:
        return Memory(
            budget.device_gib or measured.device_gib,
            budget.spill_gib or measured.spill_gib,
        )

    origins = dict(config.origins)
    for key in ("device_gib", "spill_gib"):
        if getattr(budget, key):
            origins[f"memory.{key}"] = "explicit"
    return replace(
        config,
        memory=override(config.memory),
        origins=origins,
        workers=tuple(
            replace(worker, memory=override(worker.memory)) for worker in config.workers
        ),
    )
