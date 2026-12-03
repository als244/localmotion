"""NVIDIA Nsight Systems collector for the CUDA backend."""

from collections.abc import Iterable
from pathlib import Path
from shutil import which
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .settings import ProfilerSettings


DEFAULT_EXECUTABLE = "nsys"
REPORT_NAME = "trace.nsys-rep"


def normalize_report_name(report: Path) -> None:
    """Give a single captured range its stable public filename after Nsight exits."""
    reports = list(report.parent.glob(f"{report.stem}*.nsys-rep"))
    if not reports or reports == [report]:
        return
    # Nsight 2025.6 and later number the files produced in repeat mode,
    # including the first and only range. One report must cover our whole window.
    numbered = report.with_suffix(".1.nsys-rep")
    if reports != [numbered] or not numbered.is_file() or numbered.is_symlink():
        raise ValueError("expected a single Nsight report for the capture window")
    numbered.rename(report)


def collector_command(
    settings: "ProfilerSettings", worker: Iterable[object], output: str | Path
) -> list[str]:
    executable = which(settings.executable)
    if executable is None:
        raise FileNotFoundError(f"Nsight Systems executable: {settings.executable}")
    command = [
        executable,
        "profile",
        "--trace=cuda,nvtx,osrt",
        f"--cuda-flush-interval={settings.cuda_flush_interval_ms}",
        "--sample=none",
        "--cpuctxsw=none",
        "--osrt-threshold=10000",
        "--capture-range=cudaProfilerApi",
        # Keep the session open after our single start/stop pair. `stop`
        # imports the report while the worker still holds its pinned pool;
        # `repeat` ends collection but finalizes after the worker exits.
        # Do not use repeat:1: reaching its limit finalizes immediately.
        "--capture-range-end=repeat",
        "--wait=all",
        "--force-overwrite=false",
        f"--output={Path(output)}",
    ]
    if settings.gpu_metrics:
        command += [
            "--gpu-metrics-devices=cuda-visible",
            f"--gpu-metrics-frequency={settings.gpu_metrics_frequency}",
        ]
    return command + list(map(str, worker))
