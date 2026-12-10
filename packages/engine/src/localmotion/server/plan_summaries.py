"""Publish bounded immutable inspection pages while the creation owns its Plans."""

import hashlib
import io
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace

from localmotion.diagnostics.occupancy.page import script_json
from localmotion.reporting.training_plans import (
    family_parameter_summary,
    scheduled_tokens,
    shared_plan_views,
)
from localmotion.training.preparation.artifacts.inspection import summary_rows
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion_client._records import Value, mapping
from localmotion_client.protocol.codec import ProtocolError, encode
from localmotion_client.protocol.plans import (
    MAX_SUMMARY_ROWS,
    PlanSummaryPage,
    PlanSummaryRow,
    summary_id,
)
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.service import CONTROL_MEDIA_TYPE
from localmotion_client.protocol.training import ResolvedTraining

from .artifacts import ArtifactStore
from .startup.records import configuration_reference


def publish_summary(
    artifacts: ArtifactStore,
    plans: ArtifactRef,
    prepared: PreparedPlans,
    saved_config: ResolvedTraining,
) -> None:
    payload = encode(saved_config)
    configuration = configuration_reference(payload)
    artifacts.put(configuration, lambda _: io.BytesIO(payload))
    _publish_pages(
        artifacts,
        plans,
        _inspection_rows(artifacts, prepared),
        configuration_sha256=configuration.sha256,
        candidate_count=sum(len(rows) for rows in prepared.families.values()),
        plan_count=sum(len(plans) for plans in prepared.plans.values()),
    )


def _json_artifact(
    artifacts: ArtifactStore, prefix: str, payload: bytes
) -> ArtifactRef:
    checksum = hashlib.sha256(payload).hexdigest()
    reference = ArtifactRef(
        prefix + "." + checksum, checksum, len(payload), "application/json"
    )
    artifacts.put(reference, lambda _: io.BytesIO(payload))
    return reference


def _inspection_rows(
    artifacts: ArtifactStore, prepared: PreparedPlans
) -> Iterable[PlanSummaryRow]:
    views: dict[tuple[int, str], list[Value]] = defaultdict(list)
    for rank, identity, mode, payload in shared_plan_views(
        prepared, scheduled_tokens(prepared)
    ):
        if len(payload) > 16 << 20:
            raise ValueError("one Plan inspection view exceeds 16 MiB")
        reference = _json_artifact(artifacts, "plan-view", payload)
        views[rank, identity].append(
            mapping({"mode": mode, "data": reference.to_dict()}, "Plan view")
        )
    for row in summary_rows(prepared):
        if row.kind == "configuration":
            summary = family_parameter_summary(prepared)
            if summary is not None:
                reference = _json_artifact(
                    artifacts, "plan-parameters", script_json(summary).encode()
                )
                row = replace(
                    row, values={**row.values, "parameter_summary": reference.to_dict()}
                )
        if row.kind == "worker_plan":
            row_rank, row_id = row.values["rank"], row.values["id"]
            assert isinstance(row_rank, int) and isinstance(row_id, str)
            row = replace(
                row, values={**row.values, "views": tuple(views[row_rank, row_id])}
            )
        yield row


def _publish_pages(
    artifacts: ArtifactStore,
    plans: ArtifactRef,
    rows: Iterable[PlanSummaryRow],
    *,
    configuration_sha256: str,
    candidate_count: int,
    plan_count: int,
) -> None:
    pending: list[PlanSummaryRow] = []
    page = 0

    def encoded(values: list[PlanSummaryRow], *, last: bool = False) -> bytes:
        return encode(
            PlanSummaryPage(
                plans,
                configuration_sha256,
                page,
                None if last else page + 1,
                candidate_count,
                plan_count,
                values,
            )
        )

    def publish(payload: bytes) -> None:
        reference = ArtifactRef(
            summary_id(plans, page),
            hashlib.sha256(payload).hexdigest(),
            len(payload),
            CONTROL_MEDIA_TYPE,
        )
        artifacts.put(reference, lambda _: io.BytesIO(payload))

    for row in rows:
        # Preflight a single row before publishing any preceding page; never
        # truncate a row to hide an exceeded shared metadata bound.
        encoded([row])
        if pending:
            try:
                if len(pending) >= MAX_SUMMARY_ROWS:
                    raise ProtocolError("summary page row limit")
                encoded([*pending, row])
            except ProtocolError:
                publish(encoded(pending))
                page += 1
                pending = []
        pending.append(row)
    if not pending:
        raise ValueError("saved Plan inspection requires metadata")
    publish(encoded(pending, last=True))
