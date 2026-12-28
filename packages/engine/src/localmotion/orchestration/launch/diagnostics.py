"""Bounded failure details from the process owner, before group shutdown."""

import os
import re
import subprocess
from pathlib import Path

from .publication import _open_regular
from .supervision import OwnedProcess

_PRIVATE = re.compile(
    r"(?i)authorization|bearer\s|\b(?:hf_|sk-)[a-z0-9]|(?:password|token|secret|api[_-]?key|credential)\b[\x22']?\s*[:=]|://\S+@|[?&]signature="
)


def exit_status(child: OwnedProcess) -> int | None:
    try:
        return child.wait(timeout=0.35)
    except subprocess.TimeoutExpired:
        return None


def startup_detail(code: int | None, stderr: Path | None) -> str:
    parts = []
    if code is not None:
        parts.append(f"signal {-code}" if code < 0 else f"exit code {code}")
    if stderr is not None:
        try:
            with _open_regular(stderr) as stream:
                start = max(0, stream.seek(0, os.SEEK_END) - 2048)
                stream.seek(start)
                lines = stream.read(2048).decode("utf-8", "replace").splitlines()
        except (OSError, ValueError):
            lines = []
            start = 0
        # Discard a potentially partial line and never echo source lines
        # from tracebacks, environment dumps or common credential fields.
        for line in reversed(lines[1 if start else 0 :]):
            if not line.strip() or line[0].isspace():
                continue
            clean = "".join(c for c in line if c.isprintable())
            if _PRIVATE.search(clean):
                parts.append("stderr withheld (sensitive content)")
            else:
                parts.append(clean.encode()[:600].decode("utf-8", "ignore").strip())
            break
    return ". ".join(parts)
