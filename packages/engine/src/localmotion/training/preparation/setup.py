"""One CPU setup resolver shared by optional inspection and training creation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any, Literal, cast

from localmotion.parallelism import InputFieldPlacement, InputPlacement, Parallelism
from localmotion.training.components.preparation import (
    PreparationContext,
    ResolvedPreparationComponent,
)
from localmotion.training.components.registry import (
    Registry,
    ResolvedModel,
    ResolvedObjective,
    ResolvedOptimizer,
)
from localmotion.training.components.stacked import STACKED_PRESET
from localmotion.training.inputs.staging import input_envelope
from localmotion.training.preparation.configuration.batches import (
    build_geometry,
    resolve_update_batches,
    update_schedules,
)
from localmotion.training.preparation.configuration.expansion import (
    ExpandedPreparation,
    expand_schedules,
)
from localmotion.training.preparation.configuration.operations import (
    OperationContract,
    resolve_operations,
)
from localmotion.training.preparation.configuration.policies import (
    resolve_build_policies,
)
from localmotion.training.preparation.configuration.resolution import (
    _search,
    resolve_preparation,
)
from localmotion_client import (
    BatchConfig,
    Execution,
    Memory,
    Model,
    Objective,
    Operation,
    Optimizer,
    WorkerSettings,
)
from localmotion_client.config.preparation import BuildCandidates, PresetDefaults
from localmotion_client.inputs.validation import combined_schema
from localmotion_client.protocol.codec import encode
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.controls import Scalar
from localmotion_client.protocol.operations import OperationKey
from localmotion_client.protocol.preparation import CaptureGeometry, ResolvedPreparation
from localmotion_client.protocol.preview import PreparationEstimate, TrainingPreview
from localmotion_client.protocol.setup import TrainingSetup, training_request
from localmotion_client.protocol.training import (
    Origin,
    ResolvedTraining,
    ResolvedWorker,
    map_phase_settings,
)

from .identity import setup_sources


@dataclass(frozen=True)
class ResolvedSetup:
    config: ResolvedTraining
    context: PreparationContext
    objective: ResolvedObjective
    optimizer: ResolvedOptimizer | None
    expansions: Mapping[OperationKey, ExpandedPreparation]
    preset: ResolvedPreparationComponent
    registry: Registry = field(repr=False, compare=False)
    capture_setup: ResolvedSetup | None = None

    @cached_property
    def parameter_summary_snapshot(self) -> Mapping[str, int | str]:
        """Logical inventory shared by the templates captured in this process."""
        from localmotion.training.parameters import summarize_workload

        summary = summarize_workload(self.registry, self.config)
        return MappingProxyType(
            {
                "total": summary.total_parameters,
                "trainable": summary.trainable_parameters,
                "text": str(summary),
            }
        )

    @property
    def batches(self) -> Sequence[BatchConfig]:
        """Bounds for this layout pass, either capture rounds or executable updates."""
        return (
            self.context.batches if self.capture_setup is None else self.config.batches
        )

    @property
    def model(self) -> ResolvedModel:
        return self.context.model

    @property
    def initialization_config(self) -> ResolvedTraining:
        """Identify the installed hook that can reconstruct omitted frozen weights."""
        return replace(
            self.config,
            component_sources={
                **self.config.component_sources,
                "model": self.model.source,
            },
        )

    def with_global_batch(
        self, target: BatchConfig | Sequence[BatchConfig]
    ) -> ResolvedTraining:
        """Bind an update to the saved microbatch geometry."""
        captured = self.capture_setup or self
        config = captured.config
        original_counts = config.preparation.planning.microbatch_counts
        assert original_counts is not None
        geometry = config.capture_geometry or CaptureGeometry(
            config.batches, original_counts
        )
        batches, counts = resolve_update_batches(
            config.inputs, geometry.batches, tuple(captured.expansions.values()), target
        )
        bound = replace(
            config,
            batches=batches,
            capture_geometry=geometry,
            origins={**config.origins, "batch": "explicit"},
        )
        return _with_counts(bound, counts)

    def preview(self) -> TrainingPreview:
        describe = self.preset.component.describe_buffer
        notes: dict[str, None] = {}
        if describe is not None:
            for expansion in self.expansions.values():
                for row in expansion.candidates:
                    batch = (
                        row.batch if row.capture_batch is None else row.capture_batch
                    )
                    for partition in row.schedule.partitions:
                        if partition and (
                            note := describe(self.context, batch, partition[0])
                        ):
                            notes[note] = None
        return TrainingPreview(
            self.config,
            tuple(
                PreparationEstimate(
                    key, value.build_cases, len(value.candidates), len(value.rejected)
                )
                for key, value in self.expansions.items()
            ),
            buffer_notes=tuple(notes)[:64],
        )


def _with_counts(
    config: ResolvedTraining,
    counts: Sequence[int],
    origin: Literal["explicit", "engine_default"] = "engine_default",
) -> ResolvedTraining:
    return map_phase_settings(
        config,
        lambda phase: replace(
            phase,
            planning=replace(phase.planning, microbatch_counts=counts),
            origins={**phase.origins, "planning.microbatch_counts": origin},
        ),
    )


def capture_config(config: ResolvedTraining) -> ResolvedTraining:
    """Restore the physical settings if a caller passes an already planned setup."""
    geometry = config.capture_geometry
    if geometry is None or not config.batches:
        return config
    unbound = replace(
        config, batches=(), origins={**config.origins, "batch": "engine_default"}
    )
    return _with_counts(unbound, geometry.microbatch_counts)


def _partition_shares(
    parallelism: Parallelism, shares: Sequence[float]
) -> tuple[float, ...]:
    placement = parallelism.inputs
    assert placement is not None
    result = []
    for group in placement.partitions.groups:
        first = shares[group[0]]
        if any(shares[rank] != first for rank in group[1:]):
            raise ValueError(
                "ranks sharing an input partition must declare equal input_share"
            )
        result.append(first)
    return tuple(result)


def _partition_preparations(
    parallelism: Parallelism, preps: Sequence[ResolvedPreparation | None]
) -> tuple[ResolvedPreparation | None, ...]:
    placement = parallelism.inputs
    assert placement is not None
    result: list[ResolvedPreparation | None] = []
    for group in placement.partitions.groups:
        first = preps[group[0]]
        for rank in group[1:]:
            other = preps[rank]
            if (first is None) != (other is None):
                raise ValueError(
                    "ranks sharing an input partition must agree on "
                    "per-worker prepare overrides"
                )
            if (
                first is not None
                and other is not None
                and tuple((c.microbatch_size, c.max_datums) for c in first.cases)
                != tuple((c.microbatch_size, c.max_datums) for c in other.cases)
            ):
                raise ValueError(
                    "ranks sharing an input partition must agree on buffer geometry"
                )
        result.append(first)
    return tuple(result)


def _assemble(
    registry: Registry,
    config: ResolvedTraining,
    model: ResolvedModel,
    objective: ResolvedObjective,
    optimizer: ResolvedOptimizer | None,
    parallelism: Parallelism,
    *,
    check_sources: bool = True,
) -> ResolvedSetup:
    schema = combined_schema(model.inputs, objective.inputs)
    partition_shares: tuple[float, ...] | None = None
    partition_preps: tuple[ResolvedPreparation | None, ...] | None = None
    if config.workers:
        if len(config.workers) != parallelism.world_size:
            raise ValueError("resolved workers count must match parallelism world size")
        partition_shares = _partition_shares(
            parallelism, [w.input_share for w in config.workers]
        )
    geometry = config.capture_geometry
    context = PreparationContext(
        model,
        schema,
        tuple(geometry.batches if geometry is not None else config.batches),
        parallelism,
        partition_shares=partition_shares,
        microbatch_limits={} if geometry is None else geometry.microbatch_limits,
    )
    if (
        schema != config.inputs
        or objective.controls != config.loss_controls
        or (None if optimizer is None else optimizer.component.controls)
        != config.optimizer_controls
        or objective.participation != config.participation
        or {name: objective.outputs.get(name) for name in config.outputs}
        != config.outputs
    ):
        raise ValueError(
            "saved input/control/output contract differs from installed components"
        )
    selected: dict[str, list[Operation]] = {}
    for key in config.operations:
        if key.operation != "optim_step":
            assert key.outputs is not None
            selected.setdefault(key.operation, []).append(
                Operation(key.outputs, key.mode)
            )
    if (
        resolve_operations(objective, selected, optimizer=optimizer is not None)
        != config.operations
    ):
        raise ValueError("saved operation defaults/order or dependencies differ")
    preset = registry.resolve_preparation(
        config.preparation.preset,
        source=config.preparation.source if check_sources else None,
    )
    _search(config.preparation.planning.search)
    prepared, _ = resolve_build_policies(
        registry,
        config.preparation,
        sources=config.policy_sources,
        check_sources=check_sources,
    )
    if prepared != config.preparation:
        raise ValueError("saved preparation settings are not fully resolved")
    if config.workers:
        worker_preps: list[ResolvedPreparation | None] = []
        for w in config.workers:
            if w.preparation is None:
                worker_preps.append(None)
                continue
            if (
                w.preparation.preset != config.preparation.preset
                or w.preparation.source != config.preparation.source
                or w.preparation.planning.microbatch_counts
                != config.preparation.planning.microbatch_counts
                or len(w.preparation.cases) != len(config.preparation.cases)
            ):
                raise ValueError(
                    "per-worker preparation override must match shared preset, "
                    "case count, and microbatch counts"
                )
            _search(w.preparation.planning.search)
            checked, _ = resolve_build_policies(
                registry,
                w.preparation,
                sources=config.policy_sources,
                check_sources=check_sources,
            )
            if checked != w.preparation:
                raise ValueError(
                    "saved per-worker preparation settings are not fully resolved"
                )
            worker_preps.append(w.preparation)
        if any(item is not None for item in worker_preps):
            partition_preps = _partition_preparations(parallelism, worker_preps)
    # Bound the whole operation cross-product, not a separate allowance per
    # output set. Geometry alternatives remain distinct; no measurement or memory
    # admission is implied by these CPU descriptions.
    planning = config.preparation.planning
    counts = (
        geometry.microbatch_counts
        if geometry is not None
        else planning.microbatch_counts
    )
    assert counts is not None
    combinations = sum(key.operation != "optim_step" for key in config.operations)
    total = (
        combinations
        * len(context.batches)
        * len(config.preparation.cases)
        * len(counts)
    )
    if total > 4096:
        raise ValueError("operation/schedule expansion exceeds configured limit 4096")
    expansions = {}
    for key in config.operations:
        if key.operation == "optim_step":
            continue
        contract = OperationContract(key, objective)
        for batch in context.batches:
            input_envelope(schema, batch, contract.required_paths)
        expanded = expand_schedules(
            replace(
                config.preparation,
                source=preset.source,
                planning=replace(planning, microbatch_counts=counts),
            ),
            preset,
            context,
            contract.required_paths,
            partition_preparations=partition_preps,
        )
        if {item.batch for item in expanded.candidates} != set(
            range(len(context.batches))
        ):
            raise ValueError(
                f"operation {key.operation}/{key.outputs} has a batch option "
                "with no eligible scheduled capacities"
            )
        expansions[key] = expanded
    # A successful description must itself fit the bounded portable envelope.
    encode(config)
    captured = ResolvedSetup(
        capture_config(config),
        context,
        objective,
        optimizer,
        MappingProxyType(expansions),
        preset,
        registry,
    )
    if geometry is None or not config.batches:
        return captured
    return _update_setup(captured, config)


def _update_setup(captured: ResolvedSetup, config: ResolvedTraining) -> ResolvedSetup:
    """Expand update counts while retaining the exact family used at capture."""
    geometry = config.capture_geometry
    counts = config.preparation.planning.microbatch_counts
    assert geometry is not None and counts is not None
    updates = {}
    for key, expansion in captured.expansions.items():
        contract = OperationContract(key, captured.objective)
        for target in config.batches:
            input_envelope(config.inputs, target, contract.required_paths)
        updates[key] = update_schedules(
            expansion, config.inputs, geometry, config.batches, counts
        )
    return replace(
        captured,
        config=config,
        capture_setup=captured,
        expansions=MappingProxyType(updates),
    )


def _describe(
    registry: Registry,
    *,
    model: Model,
    objective: Objective,
    batch: BatchConfig | Sequence[BatchConfig] | None,
    memory: Memory,
    optimizer: Optimizer | None = None,
    parallelism: Parallelism | None = None,
    execution: Execution | None = None,
    operations: Mapping[str, Sequence[str | Operation]] | None = None,
    phase_options: PresetDefaults | None = None,
    workers: Sequence[WorkerSettings] | None = None,
) -> ResolvedSetup:
    for name, value, cls in (
        ("model", model, Model),
        ("objective", objective, Objective),
        ("memory", memory, Memory),
    ):
        if not isinstance(value, cls):
            raise TypeError(f"{name} requires {cls.__name__}")
    for name, optional, optional_type in (
        ("optimizer", optimizer, Optimizer),
        ("execution", execution, Execution),
        ("parallelism", parallelism, Parallelism),
    ):
        if optional is not None and not isinstance(optional, optional_type):
            raise TypeError(f"{name} requires {optional_type.__name__}")
    batches = (batch,) if isinstance(batch, BatchConfig) else tuple(batch or ())
    if (batch is not None and not batches) or any(
        not isinstance(item, BatchConfig) for item in batches
    ):
        raise ValueError("batch requires BatchConfig or a nonempty list of options")
    origins: dict[str, Origin] = {
        "model": "explicit",
        "objective": "explicit",
        "batch": "explicit",
        "memory": "explicit",
        "optimizer": "explicit" if optimizer is not None else "engine_default",
        "execution": "explicit" if execution is not None else "engine_default",
        "parallelism": "explicit" if parallelism is not None else "engine_default",
        "operations": "explicit" if operations is not None else "component",
        "model.initialize": "explicit"
        if model.initialize is not None
        else "engine_default",
    }
    execution = execution or Execution()
    requested_model = model
    for name in ("name", "lora", "implementation", "trainable"):
        origins[f"model.{name}"] = (
            "explicit" if getattr(model, name) is not None else "component"
        )
    sources: dict[str, ComponentSource] = {}
    reference_component = None
    if model.initialize is not None and model.initialize.kind == "pretrained":
        model, reference_component, sources["reference"] = (
            registry.resolve_model_reference(model)
        )
    assert model.name is not None
    resolved_model = registry.resolve_model(
        model.name, settings=model, parallelism=parallelism
    )
    assert resolved_model.settings is not None
    sources["model"] = resolved_model.source
    for name in model.precision:
        origins[f"model.precision.{name}"] = (
            "explicit" if name in requested_model.precision else "component"
        )
    resolved_objective = registry.resolve_objective(
        objective.name,
        model=resolved_model,
        config=objective.config,
        defaults=cast(Mapping[str, Scalar], objective.defaults),
    )
    sources["objective"] = resolved_objective.source
    resolved_optimizer = (
        None
        if optimizer is None
        else registry.resolve_optimizer(optimizer.name, settings=optimizer)
    )
    if resolved_optimizer is not None:
        sources["optimizer"] = resolved_optimizer.source
    for prefix, supplied, resolved in (
        ("model.config", requested_model.config, resolved_model.config),
        ("objective.config", objective.config, resolved_objective.config),
        ("objective.defaults", objective.defaults, resolved_objective.defaults),
    ):
        for name in resolved:
            origins[f"{prefix}.{name}"] = (
                "explicit" if name in supplied else "component"
            )
    if optimizer is not None and resolved_optimizer is not None:
        for name in ("config", "defaults"):
            for key in getattr(resolved_optimizer, name):
                origins[f"optimizer.{name}.{key}"] = (
                    "explicit" if key in getattr(optimizer, name) else "component"
                )
    schema = combined_schema(resolved_model.inputs, resolved_objective.inputs)
    if parallelism is None:
        parallelism = resolved_model.default_parallelism(schema)
        if resolved_model.component.default_parallelism is not None:
            origins["parallelism"] = "component"
    input_placement = parallelism.inputs
    if input_placement is None:
        if parallelism.world_size != 1:
            raise ValueError(
                "multiple workers require explicit generic input placement"
            )
        parallelism = replace(
            parallelism,
            inputs=InputPlacement.independent(
                1, fields=[InputFieldPlacement(tuple(f.path)) for f in schema.fields]
            ),
        )
        origins["parallelism.inputs"] = "engine_default"
    else:
        origins["parallelism.inputs"] = origins["parallelism"]
        if input_placement.context_parallel:
            parallelism = replace(
                parallelism,
                inputs=resolved_model.context_inputs(schema, input_placement),
            )
            origins["parallelism.inputs.fields"] = "component"
        elif not input_placement.fields:
            if any(len(group) != 1 for group in input_placement.partitions.groups):
                raise ValueError(
                    "cooperating input workers require explicit field placement"
                )
            parallelism = replace(
                parallelism,
                inputs=replace(
                    input_placement,
                    fields=[InputFieldPlacement(tuple(f.path)) for f in schema.fields],
                ),
            )
            origins["parallelism.inputs.fields"] = "engine_default"
    worker_specs: tuple[WorkerSettings, ...] | None = None
    partition_shares: tuple[float, ...] | None = None
    if workers is not None:
        if (
            not isinstance(workers, (tuple, list))
            or len(workers) != parallelism.world_size
        ):
            raise ValueError("workers count must match parallelism world size")
        worker_specs = tuple(workers)
        if any(not isinstance(item, WorkerSettings) for item in worker_specs):
            raise TypeError("workers requires WorkerSettings entries")
        if any(item.resources is not None for item in worker_specs):
            raise ValueError("portable setup workers cannot carry physical resources")
        shares = [
            1.0 if item.input_share is None else item.input_share
            for item in worker_specs
        ]
        partition_shares = _partition_shares(parallelism, shares)
        origins["workers"] = "explicit"
    geometry = None
    candidates = (
        phase_options.candidates if phase_options is not None else BuildCandidates()
    )
    if not batches or candidates.microbatch_limits:
        assert parallelism.inputs is not None
        geometry = build_geometry(
            schema,
            parallelism.inputs.partition_count,
            candidates,
            tuple(
                w.build_candidates
                for w in worker_specs or ()
                if w.build_candidates is not None
            ),
        )
        origins["batch"] = "engine_default" if not batches else "explicit"
    context = PreparationContext(
        resolved_model,
        schema,
        tuple(geometry.batches) if geometry is not None else batches,
        parallelism,
        partition_shares=partition_shares,
        microbatch_limits={} if geometry is None else geometry.microbatch_limits,
    )
    preset_name = (
        phase_options.preset
        if phase_options is not None and phase_options.preset is not None
        else resolved_model.component.preparation or STACKED_PRESET
    )
    preset = registry.resolve_preparation(preset_name)
    origins["preparation.preset"] = (
        "explicit"
        if phase_options is not None and phase_options.preset is not None
        else "component"
        if resolved_model.component.preparation is not None
        else "engine_default"
    )
    preparation, policies = resolve_build_policies(
        registry, resolve_preparation(preset, context, phase_options)
    )
    policies = dict(policies)
    resolved_workers: tuple[ResolvedWorker, ...] = ()
    if worker_specs is not None:
        worker_list: list[ResolvedWorker] = []
        unscaled_context = replace(context, partition_shares=None)
        for rank, item in enumerate(worker_specs):
            w_prep: ResolvedPreparation | None = None
            worker_options = item._phase_options()
            if worker_options is not None:
                if (
                    worker_options.preset is not None
                    and worker_options.preset != preset_name
                ):
                    raise ValueError(
                        f"worker {rank}: per-worker prepare preset must match "
                        "run preset"
                    )
                w_prep, w_policies = resolve_build_policies(
                    registry,
                    resolve_preparation(preset, unscaled_context, worker_options),
                )
                if (
                    w_prep.planning.microbatch_counts
                    != preparation.planning.microbatch_counts
                    or len(w_prep.cases) != len(preparation.cases)
                ):
                    raise ValueError(
                        f"worker {rank}: per-worker prepare override must match shared "
                        "case count and microbatch counts"
                    )
                for p_name, p_source in w_policies.items():
                    if p_name in policies and policies[p_name] != p_source:
                        raise ValueError(
                            f"worker {rank}: conflicting policy source for {p_name}"
                        )
                    policies[p_name] = p_source
            worker_list.append(
                ResolvedWorker(
                    memory=item.memory if item.memory is not None else memory,
                    input_share=1.0 if item.input_share is None else item.input_share,
                    preparation=w_prep,
                )
            )
        resolved_workers = tuple(worker_list)
    origins.update(
        {f"preparation.{name}": origin for name, origin in preparation.origins.items()}
    )
    keys = resolve_operations(
        resolved_objective, operations, optimizer=optimizer is not None
    )
    engine_source, client_source = setup_sources()
    config = ResolvedTraining(
        model=resolved_model.settings,
        objective=replace(
            objective,
            name=resolved_objective.component.id,
            config=resolved_objective.config,
            defaults=resolved_objective.defaults,
        ),
        optimizer=None if resolved_optimizer is None else resolved_optimizer.settings,
        batches=batches if geometry is None else (),
        capture_geometry=geometry,
        memory=memory,
        parallelism=parallelism,
        execution=execution,
        operations=keys,
        preparation=preparation,
        component_sources=sources,
        policy_sources=policies,
        engine_source=engine_source,
        client_source=client_source,
        inputs=schema,
        loss_controls=resolved_objective.controls,
        optimizer_controls=None
        if resolved_optimizer is None
        else resolved_optimizer.component.controls,
        outputs={
            key.outputs: resolved_objective.outputs[key.outputs]
            for key in keys
            if key.outputs is not None
        },
        participation=resolved_objective.participation,
        origins=origins,
        reference_component=reference_component,
        workers=resolved_workers,
    )
    if geometry is not None:
        config = _with_counts(config, geometry.microbatch_counts)
    result = _assemble(
        registry,
        config,
        resolved_model,
        resolved_objective,
        resolved_optimizer,
        parallelism,
    )
    if geometry is not None and batches:
        config = result.with_global_batch(batches)
        if (
            phase_options is not None
            and phase_options.planning.microbatch_counts is not None
        ):
            config = _with_counts(
                config, phase_options.planning.microbatch_counts, "explicit"
            )
        return _update_setup(result, config)
    return result


def resolve_plan_setup(
    registry: Registry,
    config: ResolvedTraining,
    *,
    check_sources: bool = False,
    check_weights: bool = True,
) -> ResolvedSetup:
    """Bind recorded contracts to installed hooks, keeping capture provenance.

    Fresh preparation also verifies that its inputs refer to the exact sources
    that described them. Saved builds, measurements and Plans contain the compiled work.
    Offline scheduling and schedule validation use pinned metadata alone.
    Execution rechecks the selected weight source before starting the workers.
    """
    sources = config.component_sources if check_sources else {}
    if config.reference_component is not None:
        component, _ = registry.model_reference(
            config.reference_component, source=sources.get("reference")
        )
        if check_weights and component.pin(config.model) != config.model:
            raise ValueError("saved pretrained metadata/revision changed")
    assert config.model.name is not None
    model = registry.resolve_model(
        config.model.name, settings=config.model, source=sources.get("model")
    )
    objective = registry.resolve_objective(
        config.objective.name,
        model=model,
        config=config.objective.config,
        defaults=cast(Mapping[str, Scalar], config.objective.defaults),
        source=sources.get("objective"),
    )
    optimizer = (
        None
        if config.optimizer is None
        else registry.resolve_optimizer(
            config.optimizer.name,
            settings=config.optimizer,
            source=sources.get("optimizer"),
        )
    )
    if (
        model.settings != config.model
        or objective.component.id != config.objective.name
        or objective.config != config.objective.config
        or objective.defaults != config.objective.defaults
        or (None if optimizer is None else optimizer.settings) != config.optimizer
    ):
        raise ValueError(
            "saved model/objective/optimizer defaults are not fully resolved"
        )
    parallelism = config.parallelism
    if parallelism.inputs is None:
        raise ValueError("saved generic parallelism is not fully resolved")
    return _assemble(
        registry,
        config,
        model,
        objective,
        optimizer,
        parallelism,
        check_sources=check_sources,
    )


def resolve_training(
    registry: Registry,
    settings: TrainingSetup | ResolvedTraining | None = None,
    **setup: Any,
) -> ResolvedSetup:
    """Describe keyword settings or recheck exactly one resolved snapshot.

    The same entry point is used by creation. No workers, model factories,
    runtime allocation, capture, compilation, measurement or search run here.
    A preview is neither a resource reservation nor a readiness certificate.
    """
    if isinstance(settings, ResolvedTraining):
        if setup:
            raise ValueError("portable settings cannot overlap setup keywords")
        setup = {"config": settings}
    elif settings is not None and not isinstance(settings, TrainingSetup):
        raise TypeError("settings requires TrainingSetup or ResolvedTraining")
    if "config" in setup:
        config = setup.pop("config")
        if setup or isinstance(settings, TrainingSetup):
            raise ValueError("config cannot overlap setup keywords")
        if not isinstance(config, ResolvedTraining):
            raise TypeError("config requires a ResolvedTraining snapshot")
        if (config.engine_source, config.client_source) != setup_sources():
            raise ValueError("saved setup engine/client source identity changed")
        return resolve_plan_setup(registry, config, check_sources=True)
    assert settings is None or isinstance(settings, TrainingSetup)
    requests = training_request(settings, setup).by_layout()
    if len(requests) != 1:
        raise ValueError("a resolved training setup describes exactly one build layout")
    requested = requests[0]
    return _describe(
        registry,
        model=requested.model,
        objective=requested.objective,
        batch=requested.global_batch,
        memory=requested.memory,
        optimizer=requested.optimizer,
        execution=requested.execution,
        operations=requested.operations,
        parallelism=requested.layout,
        workers=requested.workers,
        phase_options=requested.phase_options,
    )
