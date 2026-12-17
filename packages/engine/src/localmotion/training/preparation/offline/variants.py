"""Compare complete training updates and publish the selected executable families."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from localmotion.artifacts._values import digest
from localmotion.artifacts.collection import variant_collection, write_variants
from localmotion.diagnostics.occupancy.page import html_parts
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.planning.training.optimizer import default_optimizer_ordering
from localmotion.reporting.plan_variants import write_variant_report
from localmotion.reporting.training_plans import write_training_data
from localmotion.training.components import Registry
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.catalog import describe_bundle
from localmotion.training.preparation.artifacts.receipts import validate_archive
from localmotion.training.preparation.offline.executable import (
    for_global_batch,
    plan_case,
)
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.planning.alternatives import (
    ScheduleAlternatives,
    primary_operation,
)
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion_client import BatchConfig, PlanCandidates, PlanCase


@dataclass
class _Result:
    case_id: int
    case: PlanCase
    layout: str
    settings: dict[str, Any]
    artifact: Path | None = None
    report: Path | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None
    name: str = ""
    alternative: bool = False
    constrained: bool = False

    @property
    def scenario(self) -> str:
        return (
            "measured"
            if self.case.communication is None
            else self.case.communication.name
        )

    def row(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alternative": self.alternative,
            "scenario": self.scenario,
            "error": self.error,
            "layout": self.layout,
            **(self.summary or {}),
            "settings": self.settings,
        }


def measured_layouts(
    source: Path, scratch: Path
) -> Iterator[tuple[str, PlanningInputs]]:
    with zipfile.ZipFile(source) as archive:
        grouped = variant_collection(archive, "measure")
        if grouped is None:
            yield "default", PlanningInputs.load(source)
            return
        for row in grouped.manifest["variants"]:
            with grouped.open(row["file"]) as stream, scratch.open("wb") as output:
                grouped.verify(row["file"], stream, output)
            yield row["name"], PlanningInputs.load(scratch)


def case_settings(inputs: PlanningInputs, case: PlanCase) -> dict[str, Any]:
    """Record the requested settings alongside the selected training schedule."""
    return {
        "memory": (case.memory or inputs.config.memory).to_dict(),
        "parallelism": inputs.config.parallelism.to_dict(),
        "optimizer_ordering": case.optimizer_ordering
        or default_optimizer_ordering(
            inputs.config.parallelism.world_size,
            primary_operation(inputs.config.operations).operation,
        ),
        "communication": None
        if case.communication is None
        else case.communication.to_dict(),
        "search": {
            "recompute_fractions": case.recompute_fractions,
            "tail_save_counts": case.tail_save_counts,
            "data_orderings": case.data_orderings,
        },
    }


def _ranked(item: _Result) -> tuple[float, str]:
    seconds = item.summary["estimated_step_seconds"] if item.summary else None
    return (float("inf") if seconds is None else seconds, digest(item.settings))


def _name_results(results: list[_Result], *, explicit: bool) -> None:
    groups: dict[tuple[Any, ...], list[_Result]] = {}
    for item in results:
        key = (
            (item.case_id,)
            if explicit
            else (item.scenario, digest(item.settings["memory"]))
        )
        groups.setdefault(key, []).append(item)
    assigned: set[str] = set()
    reserved = {item.case.base_name for item in results if item.case.base_name}
    for group in groups.values():
        feasible = sorted(
            (
                item
                for item in group
                if item.summary is not None and not item.constrained
            ),
            key=_ranked,
        )
        winner = feasible[0] if feasible else None
        first = winner or group[0]
        budget = first.settings["memory"]
        base = (
            first.case.base_name
            or f"{first.scenario}-{budget['device_gib']:g}g-{budget['spill_gib']:g}g"
        )
        if explicit and first.case.base_name is None:
            base += "-" + digest(first.case.to_dict())[:8]
        layouts = {item.layout for item in group}
        orders = {item.settings["optimizer_ordering"] for item in group}
        shapes = {
            item.settings.get("build", {}).get("microbatch_size") for item in group
        }
        traversals = {digest(item.settings.get("data_ordering")) for item in group}
        for item in group:
            item.alternative = item is not winner
            item.name = base
            if item is not winner:
                bits = []
                if len(layouts) > 1:
                    bits.append(item.layout)
                if len(orders) > 1:
                    bits.append(item.settings["optimizer_ordering"].replace("_", "-"))
                if (build := item.settings.get("build")) and len(shapes) > 1:
                    bits.append(f"microbatch-{build['microbatch_size']}")
                if recomputation := item.settings.get("resolution"):
                    bits.append(recomputation.replace("_", "-"))
                ordering = item.settings.get("data_ordering")
                if ordering is not None and len(traversals) > 1:
                    bits.append(
                        f"passes-{ordering['depth']}-breadth-{ordering['breadth']}"
                    )
                if not bits:
                    bits.append(digest(item.settings)[:10])
                item.name += "--" + "--".join(bits)
                if item.name in assigned or item.name in reserved:
                    item.name += "--" + digest(item.settings)[:10]
            if item.name in assigned:
                raise ValueError(f"saved plan name collision: {item.name}")
            assigned.add(item.name)


def _publish(
    result: _Result,
    family: PreparedPlans,
    inputs: PlanningInputs,
    root: Path,
    number: int,
    *,
    save: bool,
    report: bool,
    placement: bool = True,
) -> None:
    bundle = TrainingBundle.from_prepared(
        family, {k: inputs.sources[k] for k in family.inventory.templates}
    )
    result.summary = describe_bundle(bundle, family if save and placement else None)
    result.settings.update(result.summary["settings"])
    if save:
        result.artifact = root / f"result-{number}.lm"
        bundle.save(result.artifact)
    if report:
        result.report = root / f"report-{number}.json"
        with result.report.open("wb") as data:
            write_training_data(family, data)


def _publish_alternative(
    parent: _Result,
    results: list[_Result],
    inputs: PlanningInputs,
    root: Path,
    save: bool,
    report: bool,
    family: PreparedPlans,
    resolution: str | None,
) -> None:
    settings = {**parent.settings, "resolution": resolution}
    item = _Result(
        parent.case_id, parent.case, parent.layout, settings, constrained=True
    )
    _publish(item, family, inputs, root, len(results), save=save, report=report)
    results.append(item)


def plan_variants(
    source: Path,
    destination: Path,
    report: Path | None,
    candidates: PlanCandidates | None,
    *,
    global_batch: BatchConfig | Sequence[BatchConfig] | None = None,
    save_alternatives: bool,
    report_alternatives: Sequence[str],
    workers: int | None,
    search: SearchOptions | None,
    registry: Registry,
) -> Path:
    if candidates is not None and not isinstance(candidates, PlanCandidates):
        raise TypeError("plan_candidates must be PlanCandidates")
    if type(save_alternatives) is not bool:
        raise TypeError("save_alternatives must be boolean")
    if isinstance(report_alternatives, str) or not set(report_alternatives) <= {
        "recomputation",
        "data_ordering",
    }:
        raise ValueError("report_alternatives accepts recomputation and data_ordering")
    options = candidates or PlanCandidates()
    cases = options.expand()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary)
        members = root / "variants"
        members.mkdir()
        results: list[_Result] = []
        for layout, measured in measured_layouts(source, root / "input.lm"):
            inputs = measured
            batch_error = None
            try:
                inputs = for_global_batch(measured, global_batch, registry)
            except PlanInfeasibleError as exc:
                if layout == "default":
                    raise
                batch_error = str(exc)
            for case_id, case in enumerate(cases):
                number = len(results)
                settings = case_settings(inputs, case)
                result = _Result(case_id, case, layout, settings, error=batch_error)
                results.append(result)
                if batch_error is not None:
                    continue
                alternatives = None
                if save_alternatives or (
                    report is not None
                    and (
                        report_alternatives or len(inputs.config.preparation.cases) > 1
                    )
                ):
                    alternatives = ScheduleAlternatives(
                        recomputation=save_alternatives
                        or "recomputation" in report_alternatives,
                        data_ordering=save_alternatives
                        or "data_ordering" in report_alternatives,
                        publish=partial(
                            _publish_alternative,
                            result,
                            results,
                            inputs,
                            root,
                            save_alternatives,
                            report is not None,
                        ),
                    )
                try:
                    family = plan_case(
                        inputs,
                        case,
                        workers=workers,
                        search=search,
                        registry=registry,
                        alternatives=alternatives,
                    )
                except (PlanInfeasibleError, PlanSearchExhaustedError) as exc:
                    result.error = str(exc)
                    if len(cases) == 1 and layout == "default":
                        raise
                    continue
                _publish(
                    result,
                    family,
                    inputs,
                    root,
                    number,
                    save=True,
                    report=report is not None,
                    placement=(
                        layout != "default"
                        or len(cases) > 1
                        or alternatives is not None
                        or case.base_name is not None
                        or case.communication is not None
                        or bool(report_alternatives)
                    ),
                )
                del family
        _name_results(results, explicit=options.cases is not None)
        saved = [
            r
            for r in results
            if r.artifact is not None and (not r.alternative or save_alternatives)
        ]
        regular = (
            len(results) == 1
            and bool(saved)
            and saved[0].case.base_name is None
            and saved[0].case.communication is None
            and not save_alternatives
            and not report_alternatives
        )
        if regular:
            saved[0].name = "default"
        archive = root / "plans.lm"
        if saved:
            if regular:
                assert saved[0].artifact is not None
                saved[0].artifact.replace(archive)
            else:
                for index, result in enumerate(saved):
                    assert result.artifact is not None
                    result.artifact.replace(members / f"{index}.lm")
                write_variants(archive, "plans", root, [r.row() for r in saved])
            validate_archive(archive, registry)
        if report is not None:
            report.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=report.parent) as report_tmp:
                staged = Path(report_tmp) / "plans.html"
                if regular:
                    import shutil

                    assert saved[0].report is not None
                    prefix, suffix = html_parts("Training plans")
                    with (
                        staged.open("wb") as output,
                        saved[0].report.open("rb") as data,
                    ):
                        output.write(prefix.encode())
                        shutil.copyfileobj(data, output)
                        output.write(suffix.encode())
                else:
                    write_variant_report(
                        [(r.row(), r.report) for r in results],
                        staged,
                        expand_comparison=bool(
                            report_alternatives or save_alternatives
                        ),
                    )
                staged.replace(report)
        if not saved:
            raise PlanInfeasibleError(
                "no requested plan case was admitted: "
                + "; ".join(r.error or r.name for r in results),
                kind="training_variants",
            )
        archive.replace(destination)
    return destination
