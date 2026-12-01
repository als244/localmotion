"""CPU planning from the original measured Programs for an independent allocation."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from localmotion.reporting.training_plans import write_training_report
from localmotion.training.components import load_registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.capture.failures import prune_failed_templates
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.planning.family import plan_family
from localmotion.training.preparation.setup import resolve_plan_setup


def plan_training(
    measurements: str | Path = "profile.lm",
    destination: str | Path = "plans.lm",
    *,
    report: str | Path | None = None,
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
    workers : int, optional
        CPU search workers for this allocation. Defaults to the measured
        setup's setting. Zero selects automatic parallelism.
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
    setup = resolve_plan_setup(load_registry(packages), inputs.config)
    original = capture_inventory(prepare_layouts(setup))
    inventory, rejected = prune_failed_templates(original, inputs.failures)
    family = plan_family(
        inventory,
        inputs.sources,
        inputs.communication,
        prior_rejections=rejected,
        search_workers=workers,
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
