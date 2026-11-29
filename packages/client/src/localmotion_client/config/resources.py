"""Optional deployment selection, separate from portable training settings."""

from collections.abc import Sequence
from dataclasses import dataclass

from .._records import Record, integer, number, record, text
from .batch import Memory
from .preparation import Preparation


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
    prepare : Preparation, optional
        Expert per-worker preparation override (build policies or candidates).
    input_share : float, optional
        Relative input-partition share for this worker (strictly positive;
        defaults to equal share ``1.0``). For example, ``3`` against ``1``
        scales each worker's microbatch buffers 3:1 at a common microbatch
        count while preserving global batch limits and loss normalization.
        Workers sharing one input partition must declare equal shares.

    Raises
    ------
    ValueError
        If ``resources.devices`` selects more than one device, or
        ``input_share`` is not a strictly positive finite number.
    """

    resources: Resources | None = None
    memory: Memory | None = None
    prepare: Preparation | None = None
    input_share: float | None = None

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
        if self.prepare is not None:
            object.__setattr__(
                self, "prepare", record(Preparation, self.prepare, "prepare")
            )
        if self.input_share is not None:
            share = number(self.input_share, "input_share", minimum=0)
            if share <= 0:
                raise ValueError("input_share must be strictly positive")
            object.__setattr__(self, "input_share", share)
