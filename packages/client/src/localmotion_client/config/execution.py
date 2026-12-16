"""Bounded staging and immutable execution-lifetime settings."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from .._records import Record, Value, integer, mapping, number


@dataclass(frozen=True)
class Execution(Record):
    """Settings fixed for the lifetime of a run's workers.

    Parameters
    ----------
    seed : int, default 0
        Seed of each worker's Python, NumPy and framework random streams in a
        fresh run, at least zero. A restored checkpoint keeps its saved seed
        and state. Initial weights take their seed from `Weights`.
    max_staging_bytes : int, default 2 << 30
        Bound, in bytes (2 GiB by default), on host staging: the service's
        buffer for submitted inputs, shared by pending requests, and each
        worker's input, initialization and output copies. Creating the run
        counts the whole bound against host memory.
    max_pending_requests : int, default 2
        Maximum number of submitted requests not yet complete, at least one.
        A further submission waits for one to complete.
    idle_timeout_seconds : float, optional
        Idle time, in seconds, after which the run stops and releases its
        workers. Positive. It counts only while no request is queued or
        staging. Expiry saves no checkpoint and applies no pending
        gradients. None never expires.
    profiler : mapping, optional
        Capture ``num_steps`` consecutive optimizer updates starting at the
        one-based ``start_step`` (both default to 2). Omit ``ranks`` to
        capture every worker or supply a list of global logical ranks.
        The capture spans gradient accumulation and includes timeline annotations.
        On CUDA, Nsight Systems collects device metrics on each selected GPU
        by default. Its options include ``gpu_metrics``, ``gpu_metrics_frequency``
        (10 to 200000 Hz, default 1000), and ``cuda_flush_interval_ms``
        (default 60000). Set ``nvml_nvlink=True`` to sample device-wide NVLink
        payload rates via NVML at about 1 ms intervals on supported GPUs.
        This separate sampler is off by default. None disables the profiler.
    reject_overbudget : bool, default False
        Whether a worker fails when its process holds more device memory
        than the budget, or more outside its execution pool than the
        headroom allows. False reports such overruns and continues. Pool
        bounds are enforced either way.
    verify_restore_model_code : bool, default False
        Require the exact recorded model implementation when restoring a
        checkpoint or weights export that omits frozen parameters. Restoring
        omitted weights always checks model settings and uses the recorded base.
    """

    seed: int = 0
    max_staging_bytes: int = 2 << 30
    max_pending_requests: int = 2
    idle_timeout_seconds: float | None = None
    profiler: Mapping[str, Value] | None = None
    reject_overbudget: bool = False
    verify_restore_model_code: bool = False

    def __post_init__(self) -> None:
        integer(self.seed, "seed")
        integer(self.max_staging_bytes, "max_staging_bytes", minimum=1)
        integer(self.max_pending_requests, "max_pending_requests", minimum=1)
        if type(self.reject_overbudget) is not bool:
            raise TypeError("reject_overbudget must be a bool")
        if type(self.verify_restore_model_code) is not bool:
            raise TypeError("verify_restore_model_code must be a bool")
        if (
            self.idle_timeout_seconds is not None
            and number(self.idle_timeout_seconds, "idle_timeout_seconds") <= 0
        ):
            raise ValueError("idle_timeout_seconds must be positive or None")
        if self.profiler is not None:
            object.__setattr__(self, "profiler", mapping(self.profiler, "profiler"))

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        # Existing plan summaries and checkpoint configurations are content-addressed.
        if not self.verify_restore_model_code:
            del value["verify_restore_model_code"]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        # Saved Plans and service records may contain the original capture keys.
        if isinstance(value, Mapping) and "nsys" in value:
            if "profiler" in value:
                raise ValueError("execution contains two profiler settings")
            value = dict(value)
            settings = value.pop("nsys")
            if isinstance(settings, Mapping) and "steps" in settings:
                if "num_steps" in settings:
                    raise ValueError("capture contains two window lengths")
                settings = dict(settings)
                settings["num_steps"] = settings.pop("steps")
            value["profiler"] = settings
        return super().from_dict(value)
