"""Expose the transfer phases that ran on the schedule simulator's clock."""

from collections.abc import Mapping, Sequence
from typing import Any

from localmotion.communication.requests import CollectiveRequest

from .records import LABELS


def collective_shape(
    operation: str, tensor_bytes: int, group_size: int
) -> dict[str, Any]:
    """Per-rank payloads of a measured collective geometry, including in-place calls."""
    shard = tensor_bytes // group_size
    return {
        "operation": operation,
        "label": LABELS.get(operation, operation),
        "group_size": group_size,
        "input_bytes": shard if operation == "all_gather" else tensor_bytes,
        "output_bytes": shard if operation == "reduce_scatter" else tensor_bytes,
    }


def predicted_phases(
    program: Mapping[str, Any],
    selection: Mapping[str, Any],
    collectives: Mapping[str, Sequence[CollectiveRequest]],
    rank: int | None = None,
) -> dict[str, Any]:
    simulation = selection["simulation_result"]
    actions = selection["schedule"]["actions"]
    aliases = {a["alias_group_id"]: a for a in program["alias_groups"]}
    rows: dict[str, list[dict[str, Any]]] = {"fetch": [], "evict": []}
    for action_index, index, start, end in simulation.get("transfer_phases", ()):
        action = actions[action_index]
        alias = action["alias_group_id"]
        direction = "fetch" if action["kind"] == "fetch" else "evict"
        phase = aliases[alias]["transfer"][direction][index]
        if phase["kind"] == "copy":
            data: dict[str, Any] = {
                "kind": "copy",
                "bytes": phase["bytes"],
                "label": LABELS[direction + "_copy"],
            }
        elif phase.get("resource") == "sharded_collectives" or str(
            phase.get("timing_class", "")
        ).startswith("collective_"):
            # A recipe can hold several ordered collectives inside a single
            # timed region. Each participant group implements the same operation.
            shapes = {}
            for request in collectives.get(alias, ()):
                if rank is None or rank in request.ranks:
                    shape = (
                        request.operation,
                        request.tensor_bytes,
                        len(request.ranks),
                    )
                    shapes[shape] = collective_shape(*shape)
            details = list(shapes.values())
            data = {"kind": "collective", "label": "collective"}
            if len(details) == 1:
                data.update(details[0])
            elif details:
                data.update(
                    label=" + ".join(d["label"] for d in details),
                    components=details,
                    payload_bytes=sum(
                        max(d["input_bytes"], d["output_bytes"]) for d in details
                    ),
                )
        else:
            continue
        rows[direction].append(
            {
                **data,
                "source": direction,
                "start_ns": start,
                "end_ns": end,
                "alias_group_id": alias,
                "timing": "Schedule simulation",
            }
        )

    # A single plain copy occupies its entire parent interval even in
    # earlier files. A compound recipe needs its recorded phase boundaries.
    for interval in simulation["transfer_intervals"]:
        alias, direction = interval["alias_group_id"], interval["direction"]
        recipe = (aliases[alias].get("transfer") or {}).get(direction) or ()
        if recipe and simulation.get("transfer_phases"):
            continue
        single_copy = not recipe or (len(recipe) == 1 and recipe[0]["kind"] == "copy")
        rows[direction].append(
            {
                "source": direction,
                "kind": "copy" if single_copy else "unresolved",
                "label": LABELS[direction + "_copy" if single_copy else "unresolved"],
                "bytes": interval["bytes"] if single_copy else None,
                "execution_bytes": aliases[alias]["size_bytes"],
                "host_bytes": interval["bytes"],
                "start_ns": interval["start_ns"],
                "end_ns": interval["end_ns"],
                "alias_group_id": alias,
                "timing": "Schedule simulation",
            }
        )
    for spans in rows.values():
        spans.sort(key=lambda item: item["start_ns"])
    return rows
