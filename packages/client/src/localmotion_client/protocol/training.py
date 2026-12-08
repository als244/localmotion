"""One portable, immutable setup snapshot for inspection and creation."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, Self

from .._records import Record, Value, number, record, text
from ..config import BatchConfig, Execution, Memory, Model, Objective, Optimizer
from ..parallelism import Parallelism
from .components import ComponentSource, OutputSet, Participation
from .controls import ControlSchema
from .inputs import InputSchema
from .operations import OperationKey
from .preparation import CaptureGeometry, ResolvedPreparation

type Origin = Literal["explicit", "component", "preset", "engine_default"]


@dataclass(frozen=True)
class ResolvedWorker(Record):
    """Portable per-worker compute settings resolved inside `ResolvedTraining`.

    Physical hardware placement stays outside `ResolvedTraining` (on
    `TrainingPreview` and creation requests).

    Parameters
    ----------
    memory : Memory
        Resolved device and spill memory budgets for this logical rank.
    input_share : float, default 1.0
        Positive relative share of the global batch assigned to this rank's
        input partition.
    preparation : ResolvedPreparation, optional
        Explicit per-worker preparation override, or None to inherit the run's
        shared `ResolvedTraining.preparation`.
    """

    memory: Memory
    input_share: float = 1.0
    preparation: ResolvedPreparation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "memory", record(Memory, self.memory, "memory"))
        share = number(self.input_share, "input_share", minimum=0)
        if share <= 0:
            raise ValueError("resolved worker input_share must be strictly positive")
        object.__setattr__(self, "input_share", share)
        if self.preparation is not None:
            object.__setattr__(
                self,
                "preparation",
                record(ResolvedPreparation, self.preparation, "preparation"),
            )


@dataclass(frozen=True)
class ResolvedTraining(Record):
    """A run's settings with every default filled in from the installed components.

    Returned as the ``config`` of `TrainingPreview` and by
    `TrainingClient.get_config`, and accepted as ``config`` by the
    `ServiceClient` methods that describe or create a run. It holds no
    hardware selection, weight values or run state. A model without ``initialize``
    stays without one; creating a training run from it then needs a
    checkpoint.

    Parameters
    ----------
    model : Model
        The model, named by its exact versioned ID.
    objective : Objective
        The objective, with its configuration and defaults filled in.
    optimizer : Optimizer or None
        The optimizer, or None for a run without one.
    batches : sequence of BatchConfig
        Update-wide input bounds. Empty in standalone Build and Measure artifacts.
    memory : Memory
        Device and spill budgets of each worker. Describing the run sizes
        automatic budgets, so a preview's settings hold the sizes.
    parallelism : Parallelism
        The parallelism declaration, with its input placement filled in.
    execution : Execution
        Run-time settings.
    operations : sequence of OperationKey
        The compute operations to prepare, in order. ``optim_step`` follows
        when ``forward_backward`` is prepared with an optimizer.
    preparation : ResolvedPreparation
        Build, measurement and planning settings.
    component_sources : mapping of str to ComponentSource
        Pinned sources of the components, by role: ``"model"``,
        ``"objective"``, and ``"optimizer"`` and ``"reference"`` when present.
    policy_sources : mapping of str to ComponentSource
        Pinned sources of the build policies the cases use, by policy name.
    engine_source : ComponentSource
        Pinned source of the service's engine.
    client_source : ComponentSource
        Pinned source of the client package the service resolved with.
    inputs : InputSchema
        The input fields each datum provides, for the model and objective.
    loss_controls : ControlSchema
        Per-call objective controls, passed as ``loss_params``.
    optimizer_controls : ControlSchema or None
        Per-call optimizer controls, passed as ``optim``. None without an
        optimizer.
    outputs : mapping of str to OutputSet
        The output sets the operations name, by name.
    participation : Participation
        How the objective marks the data that count toward the loss.
    origins : mapping of str to str
        Where each setting came from, by dotted setting name such as
        ``"model.initialize"``: ``"explicit"``, ``"component"`` (the
        installed component's default), ``"preset"`` or ``"engine_default"``.
    reference_component : str, optional
        ID of the installed component that resolved the model's pretrained
        weights. Set exactly when the model initializes from pretrained
        weights.
    workers : sequence of ResolvedWorker, default ()
        Optional per-worker overrides (memory budgets, relative input shares,
        and preparation overrides) ordered by logical rank. Empty when all
        workers share the run's default settings.
    capture_geometry : CaptureGeometry, optional
        Physical input scenarios used to capture the measured microbatches.
    """

    model: Model
    objective: Objective
    optimizer: Optimizer | None
    batches: Sequence[BatchConfig]
    memory: Memory
    parallelism: Parallelism
    execution: Execution
    operations: Sequence[OperationKey]
    preparation: ResolvedPreparation
    component_sources: Mapping[str, ComponentSource]
    policy_sources: Mapping[str, ComponentSource]
    engine_source: ComponentSource
    client_source: ComponentSource
    inputs: InputSchema
    loss_controls: ControlSchema
    optimizer_controls: ControlSchema | None
    outputs: Mapping[str, OutputSet]
    participation: Participation
    origins: Mapping[str, Origin]
    reference_component: str | None = None
    workers: Sequence[ResolvedWorker] = ()
    capture_geometry: CaptureGeometry | None = None

    def __post_init__(self) -> None:
        for name, cls in (
            ("model", Model),
            ("objective", Objective),
            ("memory", Memory),
            ("execution", Execution),
            ("preparation", ResolvedPreparation),
            ("engine_source", ComponentSource),
            ("client_source", ComponentSource),
            ("inputs", InputSchema),
            ("loss_controls", ControlSchema),
            ("participation", Participation),
        ):
            object.__setattr__(self, name, record(cls, getattr(self, name), name))
        if self.model.name is None:
            raise ValueError("resolved model requires its installed component")
        if self.optimizer is not None:
            object.__setattr__(
                self, "optimizer", record(Optimizer, self.optimizer, "optimizer")
            )
        if self.optimizer_controls is not None:
            object.__setattr__(
                self,
                "optimizer_controls",
                record(ControlSchema, self.optimizer_controls, "optimizer_controls"),
            )
        if (self.optimizer is None) != (self.optimizer_controls is None):
            raise ValueError(
                "resolved optimizer and its controls must be supplied together"
            )
        sources = {"model", "objective"} | (
            {"optimizer"} if self.optimizer is not None else set()
        )
        if self.reference_component is not None:
            text(self.reference_component, "reference_component")
            sources.add("reference")
        pretrained = (
            self.model.initialize is not None
            and self.model.initialize.kind == "pretrained"
        )
        if pretrained != (self.reference_component is not None) or (
            pretrained
            and self.model.initialize is not None
            and self.model.initialize.revision is None
        ):
            raise ValueError(
                "pretrained metadata requires its resolver and pinned revision"
            )
        for name in ("component_sources", "policy_sources"):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {
                        text(k, name): record(ComponentSource, v, k)
                        for k, v in getattr(self, name).items()
                    }
                ),
            )
        if self.component_sources.keys() != sources:
            raise ValueError(
                "resolved setup requires exactly its component source pins"
            )
        if self.capture_geometry is not None:
            object.__setattr__(
                self,
                "capture_geometry",
                record(CaptureGeometry, self.capture_geometry, "capture_geometry"),
            )
        if not isinstance(self.batches, (tuple, list)) or (
            not self.batches and self.capture_geometry is None
        ):
            raise ValueError("resolved setup requires explicit batch options")
        batches = tuple(record(BatchConfig, b, "batch") for b in self.batches)
        if any(b in batches[:i] for i, b in enumerate(batches)):
            raise ValueError("resolved batch options must be distinct")
        object.__setattr__(self, "batches", batches)
        if not isinstance(self.parallelism, Parallelism):
            raise TypeError("parallelism must be Parallelism")
        operations = tuple(
            record(OperationKey, op, "operation") for op in self.operations
        )
        if (
            not operations
            or len(set(operations)) != len(operations)
            or all(op.operation == "optim_step" for op in operations)
        ):
            raise ValueError(
                "resolved operations require distinct compute combinations"
            )
        dependency = self.optimizer is not None and any(
            op.operation == "forward_backward" for op in operations
        )
        if (OperationKey("optim_step", None) in operations) != dependency:
            raise ValueError(
                "resolved operations must preserve the optimizer-only dependency"
            )
        if self.optimizer is None and any(
            op.operation in ("step", "optim_step") for op in operations
        ):
            raise ValueError("optimizer operations require a resolved optimizer")
        object.__setattr__(self, "operations", operations)
        outputs = {
            text(k, "output"): record(OutputSet, v, k) for k, v in self.outputs.items()
        }
        if outputs.keys() != {
            op.outputs for op in operations if op.outputs is not None
        }:
            raise ValueError(
                "resolved outputs must match exactly the requested combinations"
            )
        object.__setattr__(self, "outputs", MappingProxyType(outputs))
        origins = dict(self.origins)
        if "preparation.profiling" in origins:
            if "preparation.measurement" in origins:
                raise ValueError("duplicate measurement setting origin")
            origins["preparation.measurement"] = origins.pop("preparation.profiling")
        if any(
            not isinstance(k, str)
            or not k
            or v not in ("explicit", "component", "preset", "engine_default")
            for k, v in origins.items()
        ):
            raise ValueError("unknown resolved setting origin")
        object.__setattr__(self, "origins", MappingProxyType(origins))
        if not isinstance(self.workers, (tuple, list)) or len(self.workers) > 1024:
            raise ValueError("resolved workers exceed bound")
        object.__setattr__(
            self,
            "workers",
            tuple(record(ResolvedWorker, w, "worker") for w in self.workers),
        )

    def with_profiler(self, settings: Mapping[str, Value] | None) -> Self:
        """Use a run's profiler capture window with this saved computation.

        Parameters
        ----------
        settings : mapping or None
            Options accepted by `Execution.profiler`. None disables capture.

        Returns
        -------
        ResolvedTraining
            The same computation and initialization with the requested capture settings.
        """
        return self.with_run_options(replace(self.execution, profiler=settings))

    def with_run_options(self, execution: Execution) -> Self:
        """Apply run options that reuse the saved computation.

        Parameters
        ----------
        execution : Execution
            Supplies the profiler settings and the frozen-base model-code check.

        Returns
        -------
        ResolvedTraining
            This configuration with the supplied run options.
        """
        options = replace(
            self.execution,
            profiler=execution.profiler,
            verify_restore_model_code=execution.verify_restore_model_code,
        )
        if options == self.execution:
            return self
        return replace(self, execution=options)

    def worker_memory(self, rank: int) -> Memory:
        """Return the resolved memory budget for one logical worker.

        Parameters
        ----------
        rank : int
            Logical worker rank.

        Returns
        -------
        Memory
            Device and spill memory budgets for ``rank``.
        """
        return self.workers[rank].memory if self.workers else self.memory

    def worker_input_share(self, rank: int) -> float:
        """Return the resolved relative input share for one logical worker.

        Parameters
        ----------
        rank : int
            Logical worker rank.

        Returns
        -------
        float
            Positive relative input share for ``rank``.
        """
        return self.workers[rank].input_share if self.workers else 1.0

    def worker_preparation(self, rank: int) -> ResolvedPreparation:
        """Return the resolved preparation settings for one logical worker.

        Parameters
        ----------
        rank : int
            Logical worker rank.

        Returns
        -------
        ResolvedPreparation
            Per-worker preparation override when present, otherwise the shared
            `preparation`.
        """
        if self.workers and self.workers[rank].preparation is not None:
            prep = self.workers[rank].preparation
            assert prep is not None
            return prep
        return self.preparation

    def has_automatic_memory(self) -> bool:
        """Report whether any shared or per-worker memory budget is automatic.

        Returns
        -------
        bool
            True if the shared or any per-worker budget has a zero device or
            spill size.
        """
        budgets = (
            tuple(w.memory for w in self.workers) if self.workers else (self.memory,)
        )
        return any(m.device_gib == 0 or m.spill_gib == 0 for m in budgets)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the resolved setup to JSON-compatible plain values.

        Returns
        -------
        dict
            The serialized setup record.
        """
        value = super().to_dict()
        if self.capture_geometry is None:
            del value["capture_geometry"]
        value["parallelism"] = self.parallelism.to_dict()
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        """Parse a resolved setup record from JSON-compatible plain values.

        Parameters
        ----------
        value : mapping
            Serialized setup fields, as returned by `to_dict`.

        Returns
        -------
        ResolvedTraining
            The validated resolved setup.

        Raises
        ------
        TypeError
            If ``value`` is not a mapping or a field has the wrong type.
        ValueError
            If a field is missing, unknown, or invalid.
        """
        if not isinstance(value, Mapping):
            raise TypeError("ResolvedTraining requires an object")
        parsed = dict(value)
        parallelism = parsed.get("parallelism")
        if isinstance(parallelism, Mapping):
            parsed["parallelism"] = Parallelism.from_dict(parallelism)
        return super().from_dict(parsed)


def map_phase_settings(
    config: ResolvedTraining,
    transform: Callable[[ResolvedPreparation], ResolvedPreparation],
) -> ResolvedTraining:
    """Apply a phase override to the shared and explicit worker records."""
    shared = transform(config.preparation)
    return replace(
        config,
        preparation=shared,
        workers=tuple(
            replace(worker, preparation=transform(worker.preparation))
            if worker.preparation is not None
            else worker
            for worker in config.workers
        ),
        origins={
            **config.origins,
            **{f"preparation.{key}": origin for key, origin in shared.origins.items()},
        },
    )
