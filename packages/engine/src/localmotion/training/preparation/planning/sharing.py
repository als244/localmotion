"""Choose one measured implementation for equivalent physical workers."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.artifacts.pool_memory import PoolMemoryMeasurement
from localmotion.artifacts.program import Program
from localmotion.communication.info import CommunicationInfo
from localmotion.schema import TASK_FORM_KEY
from localmotion.training.preparation.capture.templates import TemplateUse


def plan_sources(plans: Mapping[int, Mapping[str, Plan]]) -> set[str]:
    """Retain a representative even when its original candidate was not selected."""
    return {
        key
        for worker in plans.values()
        for plan in worker.values()
        for key in (plan.program.bindings.get("preparation_template", {}).get("id"),)
        if key is not None
    }


def _ownership(value: Mapping[str, Any]) -> dict[str, Any]:
    # These describe staging/publication ownership, not the captured function.
    # In particular, contributes_loss, output geometry and placement stay exact.
    return {
        key: item
        for key, item in value.items()
        if key not in {"logical_rank", "buffer"}
    }


def computation_identity(program: Program, *, for_kernel_reuse: bool = False) -> str:
    """Compare source computation and hardware, independently of tuning winners.

    All ranks execute the representative's complete binary/measurement/Plan, never a
    schedule paired with a different local implementation. The pre-finalization
    task digest binds the graph, ABI, compiler and providers. Other physical IR,
    runtime bindings, model declarations and hardware must also match. Distinct
    loss ownership, model shards, shapes or hardware therefore stay separate.
    """
    value = program.to_dict()
    bindings = value["bindings"]
    if (
        for_kernel_reuse
        and program.parallelism is not None
        and program.parallelism.inputs is not None
        and program.parallelism.inputs.context_parallel
    ):
        # Context peers have different *sample values* for their rows and
        # position metadata. These are runtime tensor inputs. Keep geometry,
        # sources, aliasing, constants and the graph in the kernel identity.
        # Exact samples remain in each measured Program and Plan.
        for description in bindings.get("task_inputs", {}).values():
            for source in description.get("provenance", ()):
                if source.get("role") == "control":
                    source.pop("value", None)
                    source.pop("value_bytes", None)
    template = bindings["preparation_template"]
    template.pop("id")
    template["binding"] = _ownership(template["binding"])
    if "training_operation" in bindings:
        bindings["training_operation"] = _ownership(bindings["training_operation"])
    finalized = program.bindings.get("finalized_tasks", {})
    for row in value["task_definitions"]:
        key = row[TASK_FORM_KEY]
        if key in finalized:
            identity = finalized[key]
            if digest(identity) != row["compatibility_digest"] or identity[
                "inductor_kernels"
            ] != program.bindings.get("inductor_kernels", {}).get(key):
                raise ValueError(
                    f"task {key}: invalid finalized implementation identity"
                )
            row["compatibility_digest"] = identity["task"]
            # Device placement is a resolved property of the original task.
            row["output_devices"] = plain(identity["output_devices"])
            if key in value["executables"]:
                value["executables"][key] = identity["task"]
    for name in (
        "finalized_tasks",
        "unfinalized",
        "triton_choices",
        "inductor_kernels",
        "operator_preparation",
        "manifests",
        "allocation_coverage",
    ):
        bindings.pop(name, None)
    value.pop("operator_binaries", None)
    return digest(value)


def representative_sources(
    sources: Mapping[str, MeasuredProgram],
    pool_memory: Mapping[int, PoolMemoryMeasurement | None] | None = None,
    communication: Mapping[str, CommunicationInfo] | None = None,
) -> dict[str, str]:
    """Map equivalent captures to one deterministic, measured implementation.

    Rank-local input bindings and initialization remain in the setup inventory.
    Timing noise does not create additional searches or diverging schedules.
    Pool calibration, when supplied, must match before a Plan can be shared.
    """
    groups: dict[tuple[str, str | None, str | None, str | None], str] = {}
    result = {}
    ordered = sorted(
        sources,
        key=lambda key: (
            sources[key].program.bindings["preparation_template"]["binding"][
                "logical_rank"
            ],
            key,
        ),
    )
    for key in ordered:
        source = sources[key]
        rank = source.program.bindings["preparation_template"]["binding"][
            "logical_rank"
        ]
        pool = None if pool_memory is None else pool_memory[rank]
        # Explicit hypothetical per-worker costs are different planning inputs.
        # Ordinary measurement noise is not; use the representative's evidence.
        estimated = any(
            task.metadata.get("duration_kind") == "estimated"
            for task in source.task_measurements.values()
        )
        comm = None if communication is None else communication[key]
        identity = (
            computation_identity(source.program),
            None if pool is None else digest(pool.to_dict()),
            digest(source.measurements.to_dict()) if estimated else None,
            digest(comm.to_dict())
            if comm is not None and comm.metadata.get("timing_kind") == "estimated"
            else None,
        )
        result[key] = groups.setdefault(identity, key)
    return result


def representative_use(
    use: TemplateUse, representatives: Mapping[str, str]
) -> TemplateUse:
    return replace(use, template=representatives[use.template])


@dataclass(frozen=True)
class MeasurementOutlier:
    """An equivalent worker whose measured compute time exceeds its representative."""

    rank: int
    template: str
    representative_rank: int
    representative_template: str
    member_seconds: float
    representative_seconds: float
    ratio: float


def _measured_compute_seconds(source: MeasuredProgram) -> dict[str, float]:
    return {
        key: float(measurement.duration_seconds)
        for key, measurement in source.task_measurements.items()
        if measurement.duration_seconds is not None
        and measurement.duration_seconds > 0
        and measurement.metadata.get("duration_kind") != "estimated"
    }


def measurement_outliers(
    sources: Mapping[str, MeasuredProgram],
    representatives: Mapping[str, str],
    *,
    tolerance: float = 0.10,
) -> tuple[MeasurementOutlier, ...]:
    """Compare equivalent members' compute durations against their representative.

    The representative's measurements stay authoritative for planning. Any
    member whose summed duration over shared measured tasks exceeds the
    representative by more than ``tolerance`` (default 10%) is returned so the
    preparation summary can flag slow or throttled hardware.
    """
    if tolerance <= 0:
        raise ValueError("outlier tolerance must be positive")
    totals_by_key: dict[str, dict[str, float]] = {}
    outliers: list[MeasurementOutlier] = []
    for key, rep_key in sorted(representatives.items()):
        if key == rep_key or key not in sources or rep_key not in sources:
            continue
        member_times = totals_by_key.setdefault(
            key, _measured_compute_seconds(sources[key])
        )
        rep_times = totals_by_key.setdefault(
            rep_key, _measured_compute_seconds(sources[rep_key])
        )
        common = member_times.keys() & rep_times.keys()
        if not common:
            continue
        member_total = sum(member_times[k] for k in common)
        rep_total = sum(rep_times[k] for k in common)
        if rep_total <= 0:
            continue
        ratio = member_total / rep_total
        if ratio - 1.0 > tolerance:
            member_rank = int(
                sources[key].program.bindings["preparation_template"]["binding"][
                    "logical_rank"
                ]
            )
            rep_rank = int(
                sources[rep_key].program.bindings["preparation_template"]["binding"][
                    "logical_rank"
                ]
            )
            outliers.append(
                MeasurementOutlier(
                    rank=member_rank,
                    template=key,
                    representative_rank=rep_rank,
                    representative_template=rep_key,
                    member_seconds=member_total,
                    representative_seconds=rep_total,
                    ratio=ratio,
                )
            )
    return tuple(sorted(outliers, key=lambda item: (item.rank, item.template)))
