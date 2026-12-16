"""CPU-only execution profiler settings and rank selection."""

import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self, cast

from .nsight import DEFAULT_EXECUTABLE, collector_command


@dataclass(frozen=True)
class ProfilerSettings:
    """Collect a contiguous interval of one-based, complete training updates.

    ``rank_command`` runs inside the distributed launcher, before CUDA imports,
    to isolate one GPU and start one collector per rank. The worker uses the
    existing cudaProfilerApi boundaries and independent ``profiler_annotations``
    toggle. ``output_dir=None`` defaults to the benchmark run's measurement folder;
    custom launchers supply their common output directory to ``rank_command``.
    Hardware metrics require permission on the selected devices.
    """

    start_step: int = 2
    num_steps: int = 2
    gpu_metrics: bool = True
    gpu_metrics_frequency: int = 1000
    executable: str = DEFAULT_EXECUTABLE
    output_dir: str | Path | None = None
    # Buffer CUDA activity across short update windows. On CUDA 11+, the
    # collector's flush-on-fill mode can stall the worker inside a launch.
    cuda_flush_interval_ms: int = 60_000
    ranks: tuple[int, ...] | None = None
    nvml_nvlink: bool = False

    def __post_init__(self) -> None:
        for name in ("start_step", "num_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.ranks is not None:
            if not isinstance(self.ranks, (list, tuple)) or any(
                type(rank) is not int or not 0 <= rank < 65536 for rank in self.ranks
            ):
                raise ValueError("profiler ranks must be a list of global rank IDs")
            if len(set(self.ranks)) != len(self.ranks):
                raise ValueError("profiler ranks must be distinct")
            object.__setattr__(self, "ranks", tuple(sorted(self.ranks)))
        if type(self.gpu_metrics) is not bool:
            raise TypeError("gpu_metrics must be a bool")
        if type(self.nvml_nvlink) is not bool:
            raise TypeError("nvml_nvlink must be a bool")
        if (
            type(self.cuda_flush_interval_ms) is not int
            or self.cuda_flush_interval_ms < 0
        ):
            raise ValueError("cuda_flush_interval_ms must be a nonnegative integer")
        if (
            type(self.gpu_metrics_frequency) is not int
            or not 10 <= self.gpu_metrics_frequency <= 200_000
        ):
            raise ValueError("gpu_metrics_frequency must be 10-200000 Hz")
        if not isinstance(self.executable, str) or not self.executable:
            raise ValueError("executable must be a nonempty collector executable name")
        if self.output_dir is not None:
            if not isinstance(self.output_dir, (str, Path)) or not str(self.output_dir):
                raise ValueError("output_dir must be a nonempty path or None")
            object.__setattr__(self, "output_dir", str(self.output_dir))

    @classmethod
    def from_settings(cls, settings: Mapping[str, object] | None) -> Self | None:
        """Resolve portable capture choices; executables and paths stay local."""
        if settings is None:
            return None
        if set(settings) - {
            "start_step",
            "num_steps",
            "ranks",
            "gpu_metrics",
            "gpu_metrics_frequency",
            "nvml_nvlink",
            "cuda_flush_interval_ms",
        }:
            raise ValueError("unknown profiler setting or deployment-only option")
        return cls(
            start_step=cast(int, settings.get("start_step", 2)),
            ranks=cast(tuple[int, ...] | None, settings.get("ranks")),
            num_steps=cast(int, settings.get("num_steps", 2)),
            gpu_metrics=cast(bool, settings.get("gpu_metrics", True)),
            nvml_nvlink=cast(bool, settings.get("nvml_nvlink", False)),
            gpu_metrics_frequency=cast(
                int, settings.get("gpu_metrics_frequency", 1000)
            ),
            cuda_flush_interval_ms=cast(
                int, settings.get("cuda_flush_interval_ms", cls.cuda_flush_interval_ms)
            ),
        )

    def validate_world(self, world_size: int) -> None:
        if self.ranks and self.ranks[-1] >= world_size:
            raise ValueError(f"profiler ranks must be below world size {world_size}")

    def includes(self, rank: int) -> bool:
        return self.ranks is None or rank in self.ranks

    def selected(self, ranks: Iterable[int]) -> tuple[int, ...]:
        return tuple(rank for rank in ranks if self.includes(rank))

    @property
    def step_numbers(self) -> range:
        return range(self.start_step, self.start_step + self.num_steps)

    def command(
        self, worker_command: Iterable[object], *, output: str | Path
    ) -> list[str]:
        """Collector command for one already isolated rank; output is a stem.

        Prefer ``rank_command`` to mask devices and check the resulting report.
        Do not wrap torchrun itself: each rank needs its own collector.
        """
        return collector_command(self, worker_command, output)

    def rank_command(
        self, worker_command: Sequence[object], *, output_dir: str | Path | None = None
    ) -> list[str]:
        """Wrap one worker command, suitable for torchrun's ``--no-python``.

        Each selected rank writes its capture manifest and profiler report to
        ``output_dir/rank-NNNNN/``.
        The directory may be shared across nodes or collected from each node
        afterward. Global rank names do not collide between nodes. Capture
        boundaries still belong to the worker's update-capture configuration.
        """
        directory = self.output_dir if output_dir is None else output_dir
        if directory is None:
            raise ValueError(
                "rank_command needs output_dir or ProfilerSettings(output_dir=...)"
            )
        return [
            sys.executable,
            *(["-S"] if sys.flags.no_site else []),
            "-u",
            "-m",
            "localmotion.orchestration.capture.worker",
            "--config",
            json.dumps(asdict(self)),
            "--output-dir",
            str(directory),
            "--",
            *map(str, worker_command),
        ]
