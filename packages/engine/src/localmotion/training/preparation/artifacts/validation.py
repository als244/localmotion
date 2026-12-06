"""Strict reconstruction of a saved capability family from installed CPU hooks."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from localmotion.artifacts._values import plain
from localmotion.diagnostics.progress import event, phase
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.artifacts.manifest import (
    candidate_value,
    manifest,
)
from localmotion.training.preparation.artifacts.plans import validate_plan
from localmotion.training.preparation.capture.templates import (
    TemplateCandidate,
    TemplateInventory,
)
from localmotion.training.preparation.planning.identity import (
    candidate_identity,
    execution_names,
    validate_measurement,
)
from localmotion.training.preparation.planning.records import (
    PlannedCandidate,
    PlanRejection,
    PreparedPlans,
)
from localmotion.training.preparation.planning.selection import (
    certificate,
    joint_memory,
)
from localmotion.training.preparation.planning.sharing import (
    plan_sources,
    representative_sources,
    representative_use,
)
from localmotion.training.preparation.planning.validation import (
    _collectives,
    _orderings,
)
from localmotion_client._records import integer, text
from localmotion_client.inputs.coverage import CoverageCertificate
from localmotion_client.protocol.operations import OperationKey

if TYPE_CHECKING:
    from localmotion.training.preparation.artifacts.bundle import TrainingBundle


def _case(row: Mapping[str, Any]) -> tuple[OperationKey, int, int, int, int | None]:
    return (
        OperationKey.from_dict(row["operation"]),
        integer(row["batch"], "batch"),
        integer(row["case"], "case"),
        integer(row["count"], "count", minimum=1),
        integer(row["capture_batch"], "capture batch")
        if "capture_batch" in row
        else None,
    )


def _candidate(
    row: Mapping[str, Any], source: TemplateCandidate, bundle: TrainingBundle
) -> PlannedCandidate:
    ordering = (
        None
        if row["ordering"] is None
        else StepDataOrdering.from_dict(row["ordering"], "ordering")
    )
    if ordering not in _orderings(source):
        raise ValueError("saved candidate traversal was not prepared")
    workers = dict.fromkeys(source.workers, execution_names(source, ordering))
    if any(
        name not in bundle.plans.get(rank, {})
        for rank, worker in workers.items()
        for name in worker.members()
    ):
        raise ValueError("bundle is missing a required worker Plan dependency")
    result = PlannedCandidate(
        candidate_identity(source, ordering),
        source,
        ordering,
        MappingProxyType(workers),
        max(
            bundle.plans[rank][worker.main].timeline.makespan_ns / 1e9
            for rank, worker in workers.items()
        ),
    )
    if candidate_value(result) != row:
        raise ValueError(
            "saved candidate differs from its prepared layout or Plan identities"
        )
    return result


def recheck_bundle(
    bundle: TrainingBundle, inventory: TemplateInventory
) -> PreparedPlans:
    """Validate uploaded/prepared artifacts before the controller admits them."""
    result = bind_bundle(bundle, inventory)
    for source_key, source in bundle.sources.items():
        validate_measurement(inventory, source_key, source)
    pools = {
        rank: next(iter(plans.values())).pool_memory
        for rank, plans in bundle.plans.items()
    }
    communication = {
        use.template: bundle.plans[rank][
            getattr(row.workers[rank], role)
        ].communication_info
        for rows in result.families.values()
        for row in rows
        for rank, worker in row.source.workers.items()
        for role in ("main", "optimizer")
        for use in (getattr(worker, role),)
        if use is not None
    }
    communication.update(
        {
            key: plan.communication_info
            for plans in bundle.plans.values()
            for plan in plans.values()
            for key in (
                plan.program.bindings.get("preparation_template", {}).get("id"),
            )
            if key is not None
        }
    )
    representatives = representative_sources(bundle.sources, pools, communication)
    distinct = {}
    for rows in result.families.values():
        for row in rows:
            for rank, worker in row.source.workers.items():
                for role in ("main", "optimizer"):
                    use = getattr(worker, role)
                    if use is None:
                        continue
                    name = getattr(row.workers[rank], role)
                    plan = bundle.plans[rank][name]
                    use = representative_use(use, representatives)
                    identity = (use, row.ordering if role == "main" else None, id(plan))
                    distinct[identity] = (use, row.ordering, plan)
    event(
        f"Validate {len(distinct)} distinct Plans "
        f"for {len(bundle.plans)} logical workers"
    )
    for index, (use, ordering, plan) in enumerate(distinct.values(), 1):
        with phase(
            f"Plan {index}/{len(distinct)} · {use.kind} · {use.count} microbatches"
        ):
            validate_plan(inventory, use, ordering, bundle.sources[use.template], plan)
    return result


def bind_bundle(bundle: TrainingBundle, inventory: TemplateInventory) -> PreparedPlans:
    """Reconstruct a family whose exact artifact the controller already checked.

    This is also the first part of strict validation. Worker bootstrap may use it
    only after checking the controller's privately granted artifact checksum and
    resolving the exact installed component sources. It does not authorize an
    uploaded bundle or replace ``TrainingBundle.recheck`` at the service boundary.
    """
    if bundle.config != inventory.layouts.setup.config:
        raise ValueError("bundle and prepared setup differ")
    metadata = plain(bundle.metadata)
    if set(metadata) != {
        "candidates",
        "coverage",
        "memory",
        "rejected",
        "family_attempts",
    }:
        raise ValueError("unsupported saved family metadata schema")
    available = {
        (
            key,
            row.layout.candidate.batch,
            row.layout.candidate.case,
            row.layout.candidate.count,
            row.layout.candidate.capture_batch,
        ): row
        for key, rows in inventory.families.items()
        for row in rows
    }
    rows, seen = [], set()
    for saved in metadata["candidates"]:
        case_key = _case(saved)
        if case_key in seen or case_key not in available:
            raise ValueError("bundle has a duplicate or unprepared candidate")
        seen.add(case_key)
        rows.append(_candidate(saved, available[case_key], bundle))
    requirements = {
        (op, batch)
        for op in inventory.families
        for batch in range(len(bundle.config.batches))
    }
    if {
        (row.operation, row.batch)
        for row in rows
        if row.source.layout.candidate.fills_global_batch is not False
    } != requirements:
        raise ValueError(
            "bundle does not preserve every requested operation/batch capability"
        )
    needed_sources = {
        use.template
        for row in rows
        for worker in row.source.workers.values()
        for use in (worker.main, worker.optimizer)
        if use is not None
    } | plan_sources(bundle.plans)
    if bundle.sources.keys() != needed_sources:
        raise ValueError(
            "bundle must contain exactly the referenced source measurements"
        )
    needed_plans: dict[int, set[str]] = {}
    for row in rows:
        for rank, worker in row.source.workers.items():
            for role in ("main", "optimizer"):
                use = getattr(worker, role)
                if use is None:
                    continue
                name = getattr(row.workers[rank], role)
                needed_plans.setdefault(rank, set()).add(name)
        _collectives(row.workers, bundle.plans)
    if {rank: set(plans) for rank, plans in bundle.plans.items()} != needed_plans:
        raise ValueError("bundle must contain exactly the referenced worker Plans")
    for plans in bundle.plans.values():
        first = next(iter(plans.values()))
        if any(plan.pool_memory != first.pool_memory for plan in plans.values()):
            raise ValueError("saved worker Plans disagree on pool calibration")
    coverage = {}
    for saved in metadata["coverage"]:
        key = (
            OperationKey.from_dict(saved["operation"]),
            integer(saved["batch"], "batch"),
        )
        if key in coverage or key not in requirements:
            raise ValueError("bundle has duplicate or unexpected coverage")
        proof = CoverageCertificate.from_dict(saved["proof"])
        witness = next(
            (
                row
                for row in rows
                if (row.operation, row.batch) == key
                and row.source.layout.candidate.schedule == proof.schedule
            ),
            None,
        )
        if (
            witness is None
            or certificate(inventory, witness).to_dict() != proof.to_dict()
        ):
            raise ValueError("saved coverage has no matching admitted witness")
        coverage[key] = proof
    selected, memory = joint_memory(rows, bundle.plans)
    families = {
        key: tuple(
            sorted(
                (row for row in rows if row.operation == key),
                key=lambda c: (c.duration_seconds, c.id),
            )
        )
        for key in inventory.families
    }
    rejected = []
    for item in metadata["rejected"]:
        operation, batch, case, count, _ = _case(item)
        if type(item["search_exhausted"]) is not bool:
            raise ValueError("search_exhausted must be boolean")
        if item["ordering"] is not None:
            StepDataOrdering.from_label(item["ordering"])
        rejected.append(
            PlanRejection(
                text(item["candidate"], "candidate"),
                operation,
                batch,
                case,
                count,
                item["ordering"],
                text(item["stage"], "stage"),
                text(item["reason"], "reason"),
                item["search_exhausted"],
            )
        )
    result = PreparedPlans(
        inventory,
        MappingProxyType(families),
        MappingProxyType(selected),
        MappingProxyType(coverage),
        MappingProxyType(memory),
        tuple(rejected),
        integer(metadata["family_attempts"], "family_attempts", minimum=1),
    )
    if manifest(result) != metadata:
        raise ValueError(
            "saved family metadata differs from rechecked coverage/shared admission"
        )
    return result
