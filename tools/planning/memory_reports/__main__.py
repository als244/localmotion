"""Replan the full text update in a saved benchmark, without loading a model."""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from localmotion import load_plans
from localmotion.artifacts._values import plain
from localmotion.artifacts.budgets import MemoryBudgets
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.communication.info import CommunicationInfo
from localmotion.errors import PlanInfeasibleError, PlanSearchExhaustedError
from localmotion.measurement.apply import apply_measurements
from localmotion.planning._record_cache import sharing_planning_records
from localmotion.planning.memory_search import SearchOptions
from localmotion.planning.plan import plan_program
from localmotion.planning.shared import shared_memory
from localmotion.reporting.occupancy import occupancy_data
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.capture.templates import (
    TemplateUse,
    instantiate_program,
)
from localmotion.training.preparation.offline.inputs import PlanningInputs
from localmotion.training.preparation.offline.variants import measured_layouts
from localmotion.training.preparation.planning.sharing import (
    representative_sources,
    representative_use,
)

from .report import GIB, configuration, grid, observation, report, write_report


@dataclass(frozen=True)
class Candidate:
    label: dict
    source: MeasuredProgram
    use: TemplateUse
    communication: CommunicationInfo
    ordering: StepDataOrdering
    search: SearchOptions

    @sharing_planning_records()
    def estimate(self, budget: float, spill: float) -> dict | None:
        # The benchmark exports contain just a complete step. There are no
        # companion operations that need persistent spill reservations.
        program = instantiate_program(self.use, self.source.program)
        try:
            plan = plan_program(
                apply_measurements(program, self.source.measurements),
                memory_budgets=MemoryBudgets(int(budget * GIB), int(spill * GIB)),
                communication_info=self.communication,
                search_options=self.search,
                ordering=self.ordering,
            )
            memory = shared_memory(plan, {})
        except (PlanInfeasibleError, PlanSearchExhaustedError):
            return None
        return observation(
            occupancy_data(plan, rank=0)["summary"],
            memory.execution_bytes,
            memory.spill_bytes,
            (choice.option_id for choice in plan.selections),
        )


def candidates(
    inputs: PlanningInputs, settings: dict, ranks: int
) -> Iterator[Candidate]:
    """Use the archive's symmetric rank representative and measured build cases."""
    representatives = representative_sources(
        inputs.sources, communication=inputs.communication
    )
    planning = inputs.config.preparation.planning
    # Run each native search in a stable order. Concurrent searches sharing
    # a placement bound can otherwise return different schedules on a tie.
    search = replace(SearchOptions.from_dict(planning.search, "search"), workers=1)
    limits = settings["global_batch"]["limits"]
    for key, members in inputs.candidates.items():
        desc = inputs.descriptions[key]
        if desc["operation"] != settings["operation"]:
            continue
        capacity = desc["capacities"]["token_capacity"]
        multiple, tail = divmod(limits["token_capacity"], capacity)
        if inputs.config.batches:
            # Client exports can also contain plans for short batches.
            if (
                capacity != limits["token_capacity"]
                or desc["batch"] != settings["global_batch"]
            ):
                continue
        elif tail or not multiple:
            raise ValueError("expected a whole number of measured microbatches")
        requests = [inputs.requests[k] for k in members]
        uses = {representative_use(r.use, representatives) for r in requests}
        if (
            {r.rank for r in requests} != set(range(ranks))
            or len(requests) != ranks
            or len(uses) != 1
            or any(r.ordering != requests[0].ordering for r in requests)
        ):
            raise ValueError("expected one shared step schedule across all ranks")
        (use,) = uses
        if use.kind != "step" or (multiple > 1 and use.count != 1):
            raise ValueError("expected complete steps or single-microbatch captures")
        if (
            desc["batch"]["limits"]["max_sequence_length"]
            != limits["max_sequence_length"]
        ):
            raise ValueError("sequence length differs from the benchmark")
        # Some pipeline exports precede the choice of global batch. Expand
        # those capture templates just as Plan does for a full update.
        if multiple > 1:
            use = replace(use, count=multiple)
            orders = [
                StepDataOrdering(d, multiple // d)
                for d in range(1, multiple + 1)
                if multiple % d == 0
            ]
        else:
            orders = [requests[0].ordering]
        for order in orders:
            if order is None or order.depth * order.breadth != use.count:
                raise ValueError("inconsistent step traversal")
            yield Candidate(
                configuration(
                    inputs.config.parallelism.to_dict(), desc["build"], order.to_dict()
                ),
                inputs.sources[use.template],
                use,
                inputs.communication[use.template],
                order,
                search,
            )


def generate(source: Path, title: str, gpu: str, extra: list[float]) -> dict:
    (baseline,) = (
        p for p in load_plans(source / "plans.lm").values() if not p.alternative
    )
    settings = plain(baseline.settings)
    ranks = len(baseline.worker_memory)
    memory = settings["memory"]
    seconds = baseline.estimated_step_seconds
    del baseline
    with tempfile.TemporaryDirectory() as tmp:
        cases = [
            case
            for _, inputs in measured_layouts(
                source / "measurements.lm", Path(tmp) / "variant.lm"
            )
            for case in candidates(inputs, settings, ranks)
        ]
    if not cases:
        raise ValueError("no candidates for the reference update")
    results = {}

    def evaluate(budget: float) -> None:
        if budget in results:
            return
        print(f"Planning {len(cases)} candidates at {budget:g} GiB", flush=True)
        results[budget] = [
            (case.label, case.estimate(budget, memory["spill_gib"])) for case in cases
        ]

    for budget in sorted(set(grid(gpu, memory["device_gib"])) | set(extra)):
        evaluate(budget)
    # Narrow the first no-plan/plan interval. This is a sampling strategy,
    # not an assumption that later estimates will be monotone.
    while True:
        feasible = [b for b, rows in results.items() if any(row for _, row in rows)]
        if not feasible:
            raise ValueError("no feasible plan, including at the reference budget")
        first = min(feasible)
        low = max((b for b in results if b < first), default=0)
        if first - low <= 0.5:
            break
        evaluate((first + low) / 2)
    return report(
        title=title,
        gpu=gpu,
        settings=settings,
        ranks=ranks,
        baseline_seconds=seconds,
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory with measurements.lm and plans.lm"
    )
    parser.add_argument("output", type=Path, help="Destination memory.html")
    parser.add_argument("--title", required=True)
    parser.add_argument("--gpu", choices=("RTX 5090", "H100"), required=True)
    parser.add_argument("--extra-gib", type=float, nargs="*", default=[])
    parser.add_argument(
        "--also-run",
        nargs=2,
        action="append",
        default=[],
        metavar=("GIB", "DIRECTORY"),
        help="Mark another budget and link its sibling report directory (repeatable)",
    )
    args = parser.parse_args()
    if args.output.suffix != ".html":
        parser.error("output must be an HTML file")
    try:
        runs = [(float(b), directory) for b, directory in args.also_run]
    except ValueError:
        parser.error("--also-run expects a numeric GPU budget in GiB")
    extra = args.extra_gib + [b for b, _ in runs]
    if any(not 0 < b <= grid(args.gpu, 1)[-1] for b in extra):
        parser.error("extra budgets must be positive and within device capacity")
    data = generate(args.source, args.title, args.gpu, extra)
    write_report(data, args.output, related_runs=runs)


if __name__ == "__main__":
    main()
