"""Save the public trace and capture handles returned by LocalMotion."""

import json
from pathlib import Path
from time import monotonic, sleep

from settings import RANKS


def save_json(name, value):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_runtime(result, directory):
    if result.artifact_issues or len(result.traces) != RANKS:
        raise RuntimeError(f"Incomplete runtime traces: {result.artifact_issues}")
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for rank, trace in enumerate(result.traces):
        trace.download(raw / f"rank-{rank}.zip").result()
        name = "runtime.html" if rank == 0 else f"runtime-rank{rank}.html"
        trace.download_report(directory / name).result()


def save_profiler_captures(training, directory):
    output = directory / "nsys"
    output.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + 300
    issues = []
    for rank in range(RANKS):
        capture = training.profiler_capture(rank=rank).result()
        while capture.record.status == "pending" and monotonic() < deadline:
            sleep(1)
            capture = training.profiler_capture(rank=rank).result()
        save_json(output / f"rank-{rank}.json", capture.record.to_dict())
        if capture.record.status != "ready" or capture.report is None:
            issues.append(
                f"rank {rank}: {capture.record.status} ({capture.record.error})"
            )
        else:
            capture.report.download(output / f"rank-{rank}.nsys-rep").result()
    if issues:
        raise RuntimeError("Profiler collection failed for " + ", ".join(issues))
