"""Standalone training plan comparison, with one shared execution timeline."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from shutil import copyfileobj
from typing import Any

from localmotion.diagnostics.occupancy.page import html_parts, script_json


def write_variant_report(
    variants: Sequence[tuple[Mapping[str, Any], Path | None]], destination: Path
) -> None:
    """Keep timeline payloads separate so a browser decodes only the selected case."""
    prefix, suffix = html_parts("Training plans")
    close = "</script>"
    assert suffix.startswith(close)
    with destination.open("wb") as output:
        output.write(prefix.encode())
        output.write(script_json({"variants": [row for row, _ in variants]}).encode())
        output.write(close.encode())
        for index, (_, path) in enumerate(variants):
            if path is not None:
                output.write(
                    f'<script type="application/json" id="case-{index}">'.encode()
                )
                with path.open("rb") as data:
                    copyfileobj(data, output)
                output.write(close.encode())
        output.write(suffix[len(close) :].encode())
