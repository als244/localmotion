"""Select saved capabilities and finish whole-call CPU inputs before acceptance."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from localmotion.training.inputs.spool import InputSpool
from localmotion.training.inputs.staging import InputEnvelope
from localmotion.training.preparation.planning.records import (
    PlannedCandidate,
    PreparedPlans,
)
from localmotion.training.throughput import token_capacity
from localmotion_client.buffers import BufferBudget, BufferLease
from localmotion_client.inputs.packing import PackedAssignment
from localmotion_client.inputs.selection import (
    PackingCandidate,
    admissible_batches,
    select_packing,
    validate_snapshot,
)
from localmotion_client.inputs.validation import ValidatedBatch
from localmotion_client.inputs.values import VALIDATION_SCRATCH_BYTES
from localmotion_client.messages import MAX_BYTES, MAX_RECORDS, decode_messages
from localmotion_client.protocol.operations import OperationKey
from localmotion_client.protocol.payload import BatchSnapshot, snapshot_batch
from localmotion_client.protocol.payload_sizes import PayloadSize
from localmotion_client.protocol.requests import (
    STATE_OPERATIONS,
    ArtifactRef,
    OperationRequest,
)
from localmotion_client.protocol.results import RequestStatus

from .checkpoint import CHECKPOINT_METADATA_BYTES, ResolvedCheckpoint
from .controls import CallControls, call_controls, operation_key
from .inputs import RequestInputs
from .state import Transition


@dataclass
class PreparedCall:
    request: OperationRequest
    key: OperationKey | None
    candidate: PlannedCandidate | None
    controls: CallControls
    participates: bool | None
    budget: BufferBudget
    assignment: PackedAssignment | None = None
    spool: InputSpool | None = None
    _workspace: BufferLease | None = None
    _owned_snapshot: BatchSnapshot | None = None
    closed: bool = False
    ranks: tuple[int, ...] = ()
    restore: ResolvedCheckpoint | None = None

    def step_tokens(self) -> tuple[int, int] | None:
        """Tokens this request supplies, and tokens its candidate schedules.

        Both count the schema's scheduled token capacity over the whole
        batch, on every worker; the scheduled total includes padding. None
        for a request without inputs or a schema without one such capacity.
        """
        if self.assignment is None:
            return None
        batch = self.assignment.batch
        name = token_capacity(batch.schema)
        if name is None:
            return None
        scheduled = self.assignment.schedule.capacities(batch.schema)
        return batch.capacities[name], scheduled[name]

    def worker_plans(self, transition: Transition) -> Mapping[int, str | None]:
        """Select the saved compute or optimizer dependency for this request."""
        if self.closed:
            raise RuntimeError("prepared request inputs are closed")
        if (
            transition.request_id != self.request.identity.request_id
            or transition.command != self.request.operation
            or (
                self.participates is not None
                and transition.participates != self.participates
            )
        ):
            raise ValueError("operation transition differs from its prepared request")
        if self.candidate is None:
            if (
                self.key is not None
                or self.request.operation not in STATE_OPERATIONS
                or not self.ranks
            ):
                raise ValueError("prepared state command requires its worker ranks")
            return MappingProxyType(dict.fromkeys(self.ranks))
        assert self.key is not None
        result = {}
        for rank, worker in self.candidate.workers.items():
            plan = (
                worker.optimizer if self.key.operation == "optim_step" else worker.main
            )
            if plan is None:
                raise ValueError("prepared family is missing its required worker form")
            result[rank] = plan
        return MappingProxyType(result)

    def close(self) -> None:
        if self.spool is not None:
            self.spool.close()
            self.spool = None
        self.assignment = None
        self.restore = None
        if self._workspace is not None:
            self._workspace.close()
            self._workspace = None
        if self._owned_snapshot is not None:
            self._owned_snapshot.close()
            self._owned_snapshot = None
        self.closed = True


class PreparedRequests:
    """Runtime uses only this rechecked, jointly admitted family for its lifetime.

    This is the preprocessing callback for RequestInputs, not another execution
    loop. Construction takes PreparedPlans from preparation/bundle rechecking.
    It never captures, compiles, plans, imports model code by request, or invokes
    a model. Complete CPU preprocessing and spooling precede durable acceptance.
    """

    def __init__(
        self,
        prepared: PreparedPlans,
        *,
        cache_root: Path,
        checkpoint: Callable[[OperationRequest], ResolvedCheckpoint] | None = None,
        prefetch: Callable[[InputSpool], None] | None = None,
    ) -> None:
        self._prefetch = prefetch
        self.prepared = prepared
        self.setup = prepared.inventory.layouts.setup
        self.cache_root = cache_root
        self._checkpoint = checkpoint
        self._families = {
            key: tuple(sorted(rows, key=lambda row: (row.duration_seconds, row.id)))
            for key, rows in prepared.families.items()
        }
        if self._families.keys() != {
            key for key in self.setup.config.operations if key.operation != "optim_step"
        }:
            raise ValueError("prepared request family differs from fixed capabilities")
        for key, rows in self._families.items():
            for batch in range(len(self.setup.config.batches)):
                proof = prepared.coverage.get((key, batch))
                schedules = [
                    row.source.layout.candidate.schedule
                    for row in rows
                    if row.operation == key and row.batch == batch
                ]
                if not schedules or (
                    proof is not None and proof.schedule not in schedules
                ):
                    raise ValueError(
                        "prepared request family is missing its coverage witness"
                    )
        optimizer = [
            row
            for key, rows in self._families.items()
            if key.operation == "forward_backward"
            for row in rows
            if all(w.optimizer is not None for w in row.workers.values())
        ]
        self._optimizer = (
            min(optimizer, key=self._optimizer_cost) if optimizer else None
        )
        if (
            OperationKey("optim_step", None) in self.setup.config.operations
            and self._optimizer is None
        ):
            raise ValueError("prepared family has no optimizer-only dependency")

    def _optimizer_cost(self, row: PlannedCandidate) -> tuple[float, str]:
        costs = []
        for rank, worker in row.workers.items():
            assert worker.optimizer is not None
            costs.append(
                self.prepared.plans[rank][worker.optimizer].timeline.makespan_ns / 1e9
            )
        return max(costs), row.id

    def register(
        self, inputs: RequestInputs[PreparedCall], request: OperationRequest
    ) -> RequestStatus:
        """Derive upload limits from preparation, never from submitted byte claims."""
        if request.operation in STATE_OPERATIONS:
            return inputs.register(
                request,
                staging_bytes=CHECKPOINT_METADATA_BYTES
                if request.operation == "restore"
                else 1,
                envelope=None,
            )
        try:
            key = operation_key(self.setup, request)
        except ValueError as error:
            # Persist a normal ordered rejection without reading a rejected body.
            # A known valid bound supplies a temporary metadata slot; it does not
            # grant an unprepared capability or accept any of the payload bytes.
            rejected_bound = next(
                iter(self.prepared.inventory.layouts.staging.values())
            )
            status = inputs.register(
                request,
                staging_bytes=rejected_bound.staging_bytes,
                envelope=rejected_bound.envelope
                if request.payload is not None
                else None,
            )
            return (
                inputs.reject(
                    request.identity.request_id,
                    code="unprepared_operation",
                    message=str(error),
                )
                if status.state == "uploading"
                else status
            )
        bound = self.prepared.inventory.layouts.staging.get(key)
        if request.message_version and bound is not None:
            envelope = InputEnvelope(
                min(MAX_RECORDS, bound.envelope.max_datums),
                PayloadSize(MAX_BYTES, 64 << 10, 128 << 10, MAX_BYTES),
            )
            return inputs.register(
                request,
                staging_bytes=bound.staging_bytes
                + envelope.snapshot.staging
                + self.setup.model.component.message_workspace_bytes,
                envelope=envelope,
            )
        return inputs.register(
            request,
            staging_bytes=1 if bound is None else bound.staging_bytes,
            envelope=None if bound is None else bound.envelope,
        )

    def __call__(
        self,
        request: OperationRequest,
        snapshot: BatchSnapshot | None,
        budget: BufferBudget,
    ) -> PreparedCall:
        if request.operation in STATE_OPERATIONS:
            if snapshot is not None:
                raise ValueError("state commands have no tensor input")
            return PreparedCall(
                request,
                None,
                None,
                CallControls(),
                None,
                budget,
                ranks=tuple(self.prepared.plans),
                _workspace=budget.reserve(CHECKPOINT_METADATA_BYTES, timeout=0)
                if request.operation == "restore"
                else None,
            )
        key = operation_key(self.setup, request)
        controls = call_controls(self.setup, request, key)
        if key.operation == "optim_step":
            if snapshot is not None:
                raise ValueError("optimizer-only requests have no tensor input")
            assert self._optimizer is not None
            return PreparedCall(request, key, self._optimizer, controls, None, budget)
        bound = self.prepared.inventory.layouts.staging[key]
        owned = None
        workspace = None
        try:
            if snapshot is None:
                if request.datum_count or request.payload is not None:
                    raise ValueError("request is missing its complete input payload")
                snapshot = owned = snapshot_batch([], budget, timeout=0)
            if snapshot.closed or len(snapshot.datums) != request.datum_count:
                raise ValueError("owned payload differs from the request Datum count")
            if request.message_version:
                component = self.setup.model.component
                if component.process_messages is None:
                    raise ValueError("this model has no message processor")
                with budget.reserve(component.message_workspace_bytes, timeout=0):
                    records = component.process_messages(
                        self.setup.config, decode_messages(snapshot.datums), key
                    )
                    if len(records) != request.datum_count:
                        raise ValueError(
                            "message processing changed the number of examples"
                        )
                    # The raw upload has a single consumer. Release its slot
                    # before the normal snapshot and worker prefetch overlap.
                    snapshot.close()
                    snapshot = owned = snapshot_batch(records, budget, timeout=0)
                    del records
            workspace = budget.reserve(
                bound.workspace_bytes + VALIDATION_SCRATCH_BYTES, timeout=0
            )
            validated = validate_snapshot(snapshot, self.setup.config, key)
            participates = (
                None
                if key.operation == "forward"
                else bool(
                    validated.participating_positions(self.setup.config.participation)
                )
            )
            workspace.shrink(bound.workspace_bytes)
            candidate, assignment = self._select(key, validated)
            spool = InputSpool(
                assignment,
                {
                    key: value.inputs
                    for key, value in candidate.source.layout.bindings.items()
                },
                budget,
                root=self.cache_root,
            )
            if self._prefetch is not None:
                try:
                    self._prefetch(spool)
                except BaseException:
                    spool.close()
                    raise
            return PreparedCall(
                request,
                key,
                candidate,
                controls,
                participates,
                budget,
                assignment,
                spool,
                workspace,
                owned,
            )
        except BaseException:
            if workspace is not None:
                workspace.close()
            if owned is not None:
                owned.close()
            raise

    def resolve_checkpoint(self, call: PreparedCall) -> ArtifactRef | None:
        """Pin an alias at acceptance without changing request/deduplication bytes."""
        if call.request.operation != "restore":
            return None
        if self._checkpoint is None or call.closed or call._workspace is None:
            raise ValueError("run has no admitted checkpoint resolver")
        if call.restore is not None:
            raise RuntimeError("checkpoint was already resolved for this request")
        call.restore = self._checkpoint(call.request)
        return call.restore.reference

    def _select(
        self, key: OperationKey, validated: ValidatedBatch
    ) -> tuple[PlannedCandidate, PackedAssignment]:
        allowed = admissible_batches(validated, self.setup.config.batches)
        groups = self.setup.model.group_inputs(
            replace(validated, config=self.setup.config.batches[min(allowed)])
        )
        placement = self.setup.context.parallelism.inputs
        assert placement is not None
        selected, assignment = select_packing(
            validated,
            self.setup.config.batches,
            placement,
            [
                PackingCandidate(c.id, c.batch, c.source.layout.candidate.schedule)
                for c in self._families[key]
            ],
            proofs={
                batch: proof
                for (op, batch), proof in self.prepared.coverage.items()
                if op == key
            },
            groups=groups,
        )
        return next(c for c in self._families[key] if c.id == selected.id), assignment
