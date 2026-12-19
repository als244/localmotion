"""Standalone training plan comparison, with one shared execution timeline."""

from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import replace
from gzip import GzipFile
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from typing import Any, BinaryIO

from localmotion.diagnostics.occupancy.page import html_parts, script_json
from localmotion.reporting.bandwidth import timing_assumptions
from localmotion_client.parallelism import Parallelism, data_parallel, expert_parallel
from localmotion_client.parallelism.placements import Sharded


def _layout_labels(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Recognize exact public layouts, including their input and storage rules."""
    layouts = {
        row["layout"]: row["settings"]["parallelism"]
        for row in rows
        if row.get("settings", {}).get("parallelism")
    }
    labels = {}
    for key, record in layouts.items():
        layout = Parallelism.from_dict(record)
        floor = layout.default_parameter_storage.min_shard_bytes
        ranks = layout.world_size
        if layout.inputs is None or floor is None:
            continue
        fields = [field.path for field in layout.inputs.fields]
        outputs = layout.inputs.outputs
        if layout.parameter_placements:
            placement = next(iter(layout.parameter_placements.values()))
            if layout.num_replicas != 1 or not isinstance(placement, Sharded):
                continue
            width = layout.group(placement.group).size
            standard = expert_parallel(
                ranks,
                fields=fields,
                experts=list(layout.parameter_placements),
                ranks_per_expert_group=width,
                outputs=outputs,
                min_shard_bytes=floor,
            )
            name = (
                f"Expert parallel (EP{width})"
                if width == ranks
                else f"Expert parallel ({ranks // width} groups of {width} ranks)"
            )
            if width < ranks and layout != standard:
                # Corresponding owners can shard each expert's weights across
                # groups while non-expert state is sharded across all ranks.
                standard = replace(
                    standard,
                    default_parameter_storage=data_parallel(
                        ranks, min_shard_bytes=floor
                    ).default_parameter_storage,
                    parameter_storage={
                        pattern: replace(storage, compute_weights="sharded")
                        for pattern, storage in standard.parameter_storage.items()
                    },
                )
                name = (
                    f"Expert parallel ({ranks // width} x EP{width}, sharded weights)"
                )
        else:
            standard = data_parallel(
                ranks,
                ranks_per_replica=layout.ranks_per_replica,
                fields=fields,
                outputs=outputs,
                min_shard_bytes=floor,
            )
            name = f"Data parallel (DP{ranks})"
            if layout.num_replicas > 1:
                name = (
                    f"Data parallel ({layout.num_replicas} replicas "
                    f"of {layout.ranks_per_replica} ranks)"
                )
        if layout == standard:
            labels[key] = name
    return labels


def _write_case(index: int, path: Path, output: BinaryIO) -> None:
    """Keep small timelines readable and stream large ones into the offline page."""
    with path.open("rb") as source:
        if path.stat().st_size < 1024 * 1024:
            output.write(f'<script type="application/json" id="case-{index}">'.encode())
            copyfileobj(source, output)
        else:
            output.write(
                f'<script type="application/octet-stream" id="case-{index}" '
                'data-encoding="gzip">'.encode()
            )
            with TemporaryFile() as compressed:
                with GzipFile(
                    fileobj=compressed, mode="wb", compresslevel=3, mtime=0
                ) as stream:
                    copyfileobj(source, stream, length=1024 * 1024)
                compressed.seek(0)
                # Complete base64 groups let each block be encoded independently.
                while block := compressed.read(3 * 256 * 1024):
                    output.write(b64encode(block))
        output.write(b"</script>")


def write_variant_report(
    variants: Sequence[tuple[Mapping[str, Any], Path | None]],
    destination: Path,
    *,
    expand_comparison: bool = False,
) -> None:
    """Keep timeline payloads separate so a browser decodes only the selected case."""
    prefix, suffix = html_parts("Training plans")
    close = "</script>"
    assert suffix.startswith(close)
    with destination.open("wb") as output:
        output.write(prefix.encode())
        rows = []
        for row, _ in variants:
            scenario = row.get("settings", {}).get("communication")
            if scenario:
                row = {**row, "timing_assumptions": timing_assumptions(scenario)}
            rows.append(row)
        manifest = {
            "variants": rows,
            "layout_labels": _layout_labels(rows),
            "expand_comparison": expand_comparison,
        }
        output.write(script_json(manifest).encode())
        output.write(close.encode())
        for index, (_, path) in enumerate(variants):
            if path is not None:
                _write_case(index, path, output)
        output.write(suffix[len(close) :].encode())
