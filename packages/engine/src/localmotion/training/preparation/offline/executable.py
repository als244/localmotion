"""CPU planning from the original measured Programs for an independent allocation."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.reporting.training_plans import write_training_report
from localmotion.training.components import load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.capture.failures import prune_failed_templates
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.planning.family import plan_family
from localmotion.training.preparation.setup import resolve_plan_setup
from localmotion_client._records import mapping
from localmotion_client.config import Memory
from localmotion_client.protocol.preparation import ResolvedPreparation
from localmotion_client.protocol.training import ResolvedTraining, map_phase_settings


def plan_training(
    measurements: str | Path = "profile.lm",
    destination: str | Path = "plans.lm",
    *,
    report: str | Path | None = None,
    memory: Memory | None = None,
    search: SearchOptions | None = None,
    workers: int | None = None,
    packages: Sequence[str] = ("localmotion-workloads",),
) -> Path:
    """Plan on CPU and save a self-contained executable training bundle.

    Uses the original measured Programs and communication costs. The installed
    component packages must reproduce the recorded settings and capture layouts.
    Compatible source revisions can plan from the same measurements. A subsequent
    training service checks the bundle again before starting its workers.

    Parameters
    ----------
    measurements : str or pathlib.Path, default "profile.lm"
        Original measurement export from `PreparationHandle.export`, such
        as ``profile.lm``. The file uses the standard ZIP container format.
    destination : str or pathlib.Path, default "plans.lm"
        Output file for the executable Plans, usually ``plans.lm``.
    report : str or pathlib.Path, optional
        Output HTML file with the simulated schedules of all ranks,
        conventionally ``plans.html``. Pass a path to generate the report.
    memory : Memory, optional
        Execution budgets per worker. Omitted or zero budgets inherit the
        measured allocation. Reuse the same profile to compare different budgets.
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
    inputs = PlanningInputs.load(measurements)
    config = inputs.config
    if memory is not None:
        config = _planning_memory(config, memory)
    if workers is None:
        if search is not None:
            workers = search.workers
        elif config.preparation.origins.get("planning.workers") == "engine_default":
            workers = 8
    if search is not None or workers is not None:
        search_record = (
            None if search is None else mapping(search.to_dict(), "planning.search")
        )

        def options(phase: ResolvedPreparation) -> ResolvedPreparation:
            origins = dict(phase.origins)
            if search_record is not None:
                origins["planning.search"] = "explicit"
            if workers is not None:
                origins["planning.workers"] = "explicit"
            return replace(
                phase,
                planning=replace(
                    phase.planning,
                    search=phase.planning.search
                    if search_record is None
                    else search_record,
                    workers=phase.planning.workers if workers is None else workers,
                ),
                origins=origins,
            )

        config = map_phase_settings(config, options)
    setup = resolve_plan_setup(load_registry(packages), config)
    original = capture_inventory(prepare_layouts(setup))
    inventory, rejected = prune_failed_templates(original, inputs.failures)
    family = plan_family(
        inventory,
        inputs.sources,
        inputs.communication,
        prior_rejections=rejected,
        search_workers=workers,
        search_options=search,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary) / "plans.lm"
        TrainingBundle.from_prepared(family, inputs.sources).save(path)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=report_path.parent) as report_temporary:
                page = Path(report_temporary) / "plans.html"
                write_training_report(family, page)
                page.replace(report_path)
        path.replace(destination)
    return destination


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
