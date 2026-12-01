"""Render a training Plan family from the same rank views used by the service."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import BinaryIO

from localmotion.diagnostics.occupancy.page import html_parts, script_json
from localmotion.reporting.occupancy import occupancy_data
from localmotion.training.preparation.artifacts.inspection import summary_rows
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.throughput import token_capacity


def scheduled_tokens(prepared: PreparedPlans) -> dict[tuple[int, str], int]:
    """Tokens each worker's compute Plan is priced for, padding included.

    A Plan shared by candidates that schedule different totals has no single
    count and is left out, as is every Plan of a schema without one scheduled
    token capacity.
    """
    schema = prepared.inventory.layouts.setup.context.schema
    name = token_capacity(schema)
    if name is None:
        return {}
    totals: dict[tuple[int, str], set[int]] = {}
    for candidates in prepared.families.values():
        for candidate in candidates:
            schedule = candidate.source.layout.candidate.schedule
            total = schedule.capacities(schema)[name]
            for rank, worker in candidate.workers.items():
                totals.setdefault((rank, worker.main), set()).add(total)
    return {key: min(found) for key, found in totals.items() if len(found) == 1}


def plan_views(
    prepared: PreparedPlans,
    rank: int,
    identity: str,
    tokens: Mapping[tuple[int, str], int],
) -> Iterator[tuple[str, bytes]]:
    plan = prepared.plans[rank][identity]
    for mode, path in (("fresh", plan), ("accumulated", plan._accumulation_plan)):
        if path is not None:
            data = occupancy_data(
                path,
                description=f"Rank {rank} · {identity} · {mode}",
                tokens_per_step=tokens.get((rank, identity)),
                rank=rank,
            )
            yield mode, script_json(data).encode()


def write_training_report(prepared: PreparedPlans, destination: Path) -> None:
    prefix, suffix = html_parts("Training plans")
    with destination.open("wb") as output:
        output.write(prefix.encode())
        write_training_data(prepared, output)
        output.write(suffix.encode())


def write_training_data(prepared: PreparedPlans, output: BinaryIO) -> None:
    """Stream worker views so the report writer only holds one timeline at a time."""
    tokens = scheduled_tokens(prepared)
    output.write(b'{"rows":[')
    for index, row in enumerate(summary_rows(prepared)):
        if index:
            output.write(b",")
        output.write(script_json(row.to_dict()).encode())
    output.write(b'],"views":[')
    first = True
    for rank, plans in sorted(prepared.plans.items()):
        for identity in sorted(plans):
            for mode, data in plan_views(prepared, rank, identity, tokens):
                if not first:
                    output.write(b",")
                first = False
                view = {"rank": rank, "id": identity, "mode": mode}
                output.write(script_json(view)[:-1].encode() + b',"data":')
                output.write(data)
                output.write(b"}")
    output.write(b"]}")
