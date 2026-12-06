"""Optional deployment selection, separate from portable training settings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from .._records import Record, Value, integer, number, record, text
from .batch import Memory
from .preparation import (
    PHASE_ARGUMENTS,
    BuildCandidates,
    MeasurementConfig,
    PlanningOptions,
    PresetDefaults,
    phase_options,
)


@dataclass(frozen=True)
class Resources(Record):
    """Hardware a run's workers may use.

    Every field is optional; what is left out lets the service choose
    equivalent compatible devices. Names and device IDs come from
    `ServiceClient.list_hardware`. A selection reserves nothing.

    Parameters
    ----------
    pool : str, optional
        Compute pool, as the service operator names it.
    node : str, optional
        Node name. Required when ``devices`` holds indexes.
    gpu_type : str, optional
        GPU type, such as ``"NVIDIA GeForce RTX 5090"``. Any matching devices
        may be chosen.
    devices : sequence of str or int, optional
        Exact devices, one per worker in rank order: stable device IDs, or
        indexes into ``node``'s assigned inventory. Between 1 and 1024
        entries, without duplicates.

    Raises
    ------
    ValueError
        If a name or ID is longer than 256 characters, ``devices`` is empty
        or repeats a device, or it holds indexes without ``node``.
    """

    pool: str | None = None
    node: str | None = None
    gpu_type: str | None = None
    devices: Sequence[str | int] | None = None

    def __post_init__(self) -> None:
        for name in ("pool", "node", "gpu_type"):
            value = getattr(self, name)
            if value is not None and len(text(value, name)) > 256:
                raise ValueError(f"{name} exceeds its size bound")
        if self.devices is not None:
            if (
                not isinstance(self.devices, (tuple, list))
                or not 1 <= len(self.devices) <= 1024
            ):
                raise ValueError("devices require a nonempty bounded sequence")
            devices = tuple(self.devices)
            for value in devices:
                if isinstance(value, int):
                    integer(value, "assigned device index")
                    if self.node is None:
                        raise ValueError("device indexes require an explicit node")
                elif len(text(value, "assigned device ID")) > 256:
                    raise ValueError("assigned device ID exceeds its size bound")
            if len(set(devices)) != len(devices):
                raise ValueError("device selection contains duplicates")
            object.__setattr__(self, "devices", devices)


@dataclass(frozen=True)
class WorkerSettings(Record):
    """Per-worker overrides for heterogeneous or uneven multi-worker runs.

    Pass one `WorkerSettings` per logical rank via ``workers=[...]`` on
    `ServiceClient.describe_training`, `ServiceClient.create_training_client`,
    `ServiceClient.prepare_training`, or `ServiceClient.plan_training`. Any
    omitted field inherits the run's shared default.

    Parameters
    ----------
    resources : Resources, optional
        Hardware selector for this worker (pool, node, GPU type, or a single
        exact device). Providing per-worker ``resources`` explicitly permits
        mixing GPU types across workers in one compute pool.
    memory : Memory, optional
        Device and spill memory budgets for this worker, overriding the shared
        ``memory`` budget.
    input_share : float, optional
        Relative input-partition share for this worker (strictly positive;
        defaults to equal share ``1.0``). For example, ``3`` against ``1``
        scales each worker's microbatch buffers 3:1 at a common microbatch
        count while preserving global batch limits and loss normalization.
        Workers sharing one input partition must declare equal shares.
    build_candidates : BuildCandidates, optional
        Microbatch shapes and policies for this rank.
    measurement : MeasurementConfig, optional
        Task timing settings.
    planning : PlanningOptions, optional
        CPU planning settings.
    preparation_preset : str, optional
        Installed input geometry preset for this rank.
    external_headroom_bytes : int, optional
        Device memory reserved outside this rank's execution pool.
    reuse : mapping, optional
        Measurements to reuse.

    Raises
    ------
    ValueError
        If ``resources.devices`` selects more than one device, or
        ``input_share`` is not a strictly positive finite number.
    """

    resources: Resources | None = None
    memory: Memory | None = None
    input_share: float | None = None
    build_candidates: BuildCandidates | None = field(default=None, kw_only=True)
    measurement: MeasurementConfig | None = field(default=None, kw_only=True)
    planning: PlanningOptions | None = field(default=None, kw_only=True)
    preparation_preset: str | None = field(default=None, kw_only=True)
    external_headroom_bytes: int | None = field(default=None, kw_only=True)
    reuse: Mapping[str, Value] | None = field(default=None, kw_only=True)

    def _phase_options(self) -> PresetDefaults | None:
        supplied = {
            key: getattr(self, key)
            for key in PHASE_ARGUMENTS
            if getattr(self, key) is not None
        }
        return phase_options(supplied) if supplied else None

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        options = {old: value.pop(key) for key, old in PHASE_ARGUMENTS.items()}
        value["prepare"] = {
            key: val for key, val in options.items() if val is not None
        } or None
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        value = dict(value)
        saved = value.pop("prepare", None)
        if saved is not None:
            options = record(PresetDefaults, saved, "phase options")
            if not saved:
                saved = {"candidates": options.candidates}
            if value.keys() & PHASE_ARGUMENTS.keys():
                raise ValueError("duplicate worker phase options")
            value.update(
                {
                    key: getattr(options, old)
                    for key, old in PHASE_ARGUMENTS.items()
                    if old in saved
                }
            )
            if options.build.values:
                # Earlier worker records stored a policy applied to all of
                # their cases under prepare.build. Preserve it on re-planning.
                fixed = options.build.to_dict()
                candidates = options.candidates
                if candidates.cases is not None:
                    cases = []
                    for case in candidates.cases:
                        cases.append(
                            {
                                **case.to_dict(),
                                "build": {**fixed, **case.build.to_dict()},
                            }
                        )
                    value["build_candidates"] = BuildCandidates.from_dict(
                        {"cases": cases}
                    )
                else:
                    axes = {
                        "partition": "partitioning",
                        "chunking": "chunking",
                        "graph_pair_policy": "graph_pair_policies",
                    }
                    value["build_candidates"] = BuildCandidates.from_dict(
                        {
                            **candidates.to_dict(),
                            **{axes[k]: [v] for k, v in fixed.items()},
                        }
                    )
        return super().from_dict(value)

    def __post_init__(self) -> None:
        if self.resources is not None:
            resolved = record(Resources, self.resources, "resources")
            if resolved.devices is not None and len(resolved.devices) != 1:
                raise ValueError(
                    "per-worker resources.devices must select exactly one device"
                )
            object.__setattr__(self, "resources", resolved)
        if self.memory is not None:
            object.__setattr__(self, "memory", record(Memory, self.memory, "memory"))
        options = self._phase_options()
        if options is not None and any(
            layout is not None for layout, _ in options.candidates.by_layout()
        ):
            raise ValueError(
                "parallelism belongs to the build candidates shared by all workers"
            )
        if options is not None:
            for key, old in PHASE_ARGUMENTS.items():
                if getattr(self, key) is not None:
                    object.__setattr__(self, key, getattr(options, old))
        if self.input_share is not None:
            share = number(self.input_share, "input_share", minimum=0)
            if share <= 0:
                raise ValueError("input_share must be strictly positive")
            object.__setattr__(self, "input_share", share)
