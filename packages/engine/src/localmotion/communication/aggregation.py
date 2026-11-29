"""Per-hardware-class host rates with every worker's observations preserved."""

from collections.abc import Mapping
from typing import Any

from localmotion.artifacts._values import digest, plain

from .binding.groups import GroupBindings
from .info import CommunicationInfo


def _class_key(hardware_class: Mapping[str, Any] | str | None) -> str | None:
    if hardware_class is None:
        return None
    if isinstance(hardware_class, str):
        return hardware_class
    return digest(plain(hardware_class))


def combine_host(
    local: CommunicationInfo,
    bindings: GroupBindings | None,
    *,
    hardware_class: Mapping[str, Any] | str | None = None,
) -> CommunicationInfo:
    if bindings is None:
        return local
    class_id = _class_key(hardware_class)
    rows = bindings.gather(
        {
            "logical_rank": bindings.logical_rank,
            "hardware_class": class_id,
            **local.to_dict(),
        }
    )
    peers = [row for row in rows if row.get("hardware_class") == class_id]
    if not peers:
        peers = rows
    values = peers[0].copy()
    del values["logical_rank"]
    values.pop("hardware_class", None)
    for direction in ("fetch", "evict"):
        for suffix in ("bytes_per_second", "concurrent_bytes_per_second"):
            name = f"{direction}_{suffix}"
            values[name] = min(row[name] for row in peers)
        name = f"{direction}_latency_seconds"
        values[name] = max(row[name] for row in peers)
    values["topology"] = bindings.topology
    per_rank = sorted(
        (
            {k: v for k, v in row.items() if k != "hardware_class"}
            if class_id is None
            else row
            for row in rows
        ),
        key=lambda row: row["logical_rank"],
    )
    values["metadata"] = {
        "source": "simultaneous per-worker spill transfers",
        "spill_kind": local.metadata.get("spill_kind", "pinned_host"),
        "scope": (
            "minimum observed rates and maximum fitted latency across workers"
            if class_id is None
            else "minimum observed rates and maximum fitted latency per hardware class"
        ),
        **({} if class_id is None else {"hardware_class": class_id}),
        "per_rank": per_rank,
    }
    return CommunicationInfo.from_dict(values)
