"""Admit each resolved input/output candidate before GPU phase workers start."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from localmotion.training.inputs.adapters import InputBinding, InputLayout
from localmotion.training.inputs.staging import (
    InputStaging,
    StagingLimitError,
    admit_input_staging,
    combine_input_staging,
)
from localmotion.training.outputs import OutputLayout
from localmotion.training.preparation.capture.binding import OperationBinding
from localmotion.training.preparation.configuration.expansion import ScheduleCandidate
from localmotion.training.preparation.configuration.operations import OperationContract
from localmotion.training.preparation.setup import ResolvedSetup
from localmotion_client.inputs.coverage import CoverageCertificate, certify_coverage
from localmotion_client.inputs.coverage_bounds import CoverageError
from localmotion_client.protocol.operations import OperationKey


@dataclass(frozen=True)
class LayoutRejection:
    operation: OperationKey
    batch: int
    case: int
    count: int
    stage: str
    reason: str


class LayoutCoverageError(CoverageError):
    """No partial preparation is returned when a requested capability is absent."""

    def __init__(self, message: str, rejected: tuple[LayoutRejection, ...]) -> None:
        super().__init__(message)
        self.rejected = rejected


@dataclass(frozen=True)
class LayoutCandidate:
    operation: OperationKey
    candidate: ScheduleCandidate
    bindings: Mapping[tuple[int, int], OperationBinding]
    outputs: OutputLayout
    staging: InputStaging

    def signature(self) -> dict[str, Any]:
        """One output layout per schedule, not a copy for every worker/buffer."""
        return {
            "operation": self.operation.to_dict(),
            "batch": self.candidate.batch,
            "case": self.candidate.case,
            "count": self.candidate.count,
            "outputs": self.outputs.to_dict(),
            "inputs": [
                {"buffer": buffer, "rank": rank, "binding": binding.inputs.signature()}
                for (buffer, rank), binding in sorted(self.bindings.items())
            ],
            "staging_bytes": self.staging.staging_bytes,
            "input_spool_bytes": self.staging.spool_bytes,
        }


@dataclass(frozen=True)
class PreparedLayouts:
    setup: ResolvedSetup
    families: Mapping[OperationKey, tuple[LayoutCandidate, ...]]
    coverage: Mapping[tuple[OperationKey, int], CoverageCertificate]
    rejected: tuple[LayoutRejection, ...]
    staging: Mapping[OperationKey, InputStaging]
    captured: PreparedLayouts | None = None


def _candidate(
    setup: ResolvedSetup,
    contract: OperationContract,
    candidate: ScheduleCandidate,
    adapters: dict[tuple[Any, ...], InputBinding],
) -> LayoutCandidate:
    schema = setup.context.schema
    placement = setup.context.parallelism.inputs
    assert placement is not None
    schedule = candidate.schedule
    outputs = OutputLayout(schema, contract.outputs, schedule, placement)
    datum_outputs = tuple(
        sorted(
            name
            for name, field in contract.outputs.tensors.items()
            if field.ordering == "datum"
        )
    )
    inputs: dict[tuple[int, int], InputBinding] = {}
    bindings = {}
    capture_batch = (
        candidate.batch if candidate.capture_batch is None else candidate.capture_batch
    )
    limits = {
        **setup.context.batches[capture_batch].limits,
        **setup.context.microbatch_limits,
    }
    for buffer, ((partition, _), physical) in enumerate(
        zip(schedule.locations, schedule.buffers, strict=True)
    ):
        for rank in placement.partitions.groups[partition]:
            # Adapters depend on exactly this immutable CPU layout, not on the
            # operation name, count or candidate traversal order.
            key = (
                physical.max_datums,
                tuple(sorted(physical.fields.items())),
                rank,
                tuple(sorted(limits.items())),
                datum_outputs,
            )
            if key not in adapters:
                adapters[key] = setup.model.bind_inputs(
                    InputLayout(
                        schema, physical, placement, rank, limits, datum_outputs
                    )
                )
            inputs[buffer, rank] = adapters[key]
            bindings[buffer, rank] = OperationBinding(
                setup.model, contract, adapters[key], outputs, buffer
            )
    staging = admit_input_staging(
        schema,
        setup.batches[candidate.batch],
        placement,
        schedule,
        inputs,
        setup.config.execution,
    )
    return LayoutCandidate(
        contract.key, candidate, MappingProxyType(bindings), outputs, staging
    )


def prepare_layouts(
    setup: ResolvedSetup, *, max_bindings: int = 65536
) -> PreparedLayouts:
    """Resolve adapters, output geometry and host bounds for actual-batch packing.

    Known staging infeasibility removes only that alternative, with a reason.
    Component/schema failures propagate. Every operation and explicit batch
    option must retain at least one layout. Constructive coverage is optional.
    This CPU step constructs no tensors/models and does not certify runtime pools
    or collectives.
    """
    if type(max_bindings) is not int or max_bindings < 1:
        raise ValueError("max_bindings must be a positive integer")
    placement = setup.context.parallelism.inputs
    assert placement is not None
    total = sum(
        len(buffers) * len(group)
        for expansion in setup.expansions.values()
        for candidate in expansion.candidates
        for buffers, group in zip(
            candidate.schedule.partitions, placement.partitions.groups, strict=True
        )
    )
    if total > max_bindings:
        raise ValueError(
            f"operation/worker input bindings exceed configured limit {max_bindings}"
        )
    grouping = setup.model.component.batching
    if grouping not in ("independent", "grouped"):
        raise CoverageError(
            "whole-batch dependencies require the lower-level custom graph API"
        )
    captured = (
        prepare_layouts(setup.capture_setup, max_bindings=max_bindings)
        if setup.capture_setup is not None
        else None
    )
    adapters: dict[tuple[Any, ...], InputBinding] = {}
    families, coverage = {}, {}
    rejected = [
        LayoutRejection(key, row.batch, row.case, row.count, "capacity", row.reason)
        for key, expanded in setup.expansions.items()
        for row in expanded.rejected
    ]
    for key, expanded in setup.expansions.items():
        contract = OperationContract(key, setup.objective)
        admitted = []
        captured_cases = (
            None
            if captured is None
            else {
                (row.candidate.batch, row.candidate.case)
                for row in captured.families[key]
            }
        )
        for candidate in expanded.candidates:
            if (
                captured_cases is not None
                and (candidate.capture_batch, candidate.case) not in captured_cases
            ):
                rejected.append(
                    LayoutRejection(
                        key,
                        candidate.batch,
                        candidate.case,
                        candidate.count,
                        "capture",
                        "microbatch did not pass staging at capture",
                    )
                )
                continue
            try:
                admitted.append(_candidate(setup, contract, candidate, adapters))
            except StagingLimitError as error:
                rejected.append(
                    LayoutRejection(
                        key,
                        candidate.batch,
                        candidate.case,
                        candidate.count,
                        "staging",
                        str(error),
                    )
                )
        for batch_index, batch in enumerate(setup.batches):
            schedules = [
                row.candidate.schedule
                for row in admitted
                if row.candidate.batch == batch_index
            ]
            if not schedules:
                raise LayoutCoverageError(
                    f"{key.operation}/{key.outputs}/{key.mode}, batch {batch_index}: "
                    "no input/output candidate fits host staging",
                    tuple(rejected),
                )
            try:
                certificate = certify_coverage(
                    setup.context.schema,
                    batch,
                    placement,
                    schedules,
                    grouping=grouping,
                )
            except CoverageError:
                continue
            coverage[key, batch_index] = certificate
        families[key] = tuple(admitted)
    staging = {
        key: combine_input_staging(
            [row.staging for row in rows], setup.config.execution
        )
        for key, rows in families.items()
    }
    return PreparedLayouts(
        setup,
        MappingProxyType(families),
        MappingProxyType(coverage),
        tuple(rejected),
        MappingProxyType(staging),
        captured,
    )
