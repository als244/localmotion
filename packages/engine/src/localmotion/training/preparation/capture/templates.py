"""Count-independent capture inventory for the complete prepared layout family."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Literal

from localmotion.artifacts.program import Program, is_finalized
from localmotion.schema import MEASUREMENT_SCENARIO
from localmotion.training.components.build import ModelBuild, ModelBuildContext
from localmotion.training.components.samples import RepresentativePattern
from localmotion.training.inputs.adapters import InputLayout
from localmotion.training.outputs import OutputLayout
from localmotion.training.preparation.capture.binding import OperationBinding
from localmotion.training.preparation.configuration.layouts import (
    LayoutCandidate,
    PreparedLayouts,
)
from localmotion.training.preparation.configuration.operations import OperationContract
from localmotion_client._records import number, plain
from localmotion_client.inputs.shapes import PackingSchedule
from localmotion_client.parallelism.spec import saved_parallelism
from localmotion_client.preparation import BuildOptions
from localmotion_client.protocol.operations import OperationKey

type ProgramKind = Literal["step", "forward_backward", "forward", "optim_step"]


@dataclass(frozen=True)
class CaptureTemplate:
    id: str
    binding: OperationBinding
    build: BuildOptions
    representative: RepresentativePattern
    model_build: ModelBuild
    # Canonical JSON keeps nested provenance immutable without retaining another
    # mutable tree beside the descriptions used by the build worker.
    identity: str
    prefetch_rows: Mapping[str, int]

    @property
    def kind(self) -> ProgramKind:
        if self.binding.contract.key.operation == "forward":
            return "forward"
        if self.binding.contract.key.operation == "step":
            return "step"
        return "forward_backward"

    def signature(self) -> dict[str, Any]:
        return {"id": self.id, **json.loads(self.identity)}


@dataclass(frozen=True)
class TemplateUse:
    """The captured Program a planning request uses, and for what operation.

    Attributes
    ----------
    template : str
        ID of the capture template, a key of `PlanningInputs.sources`.
    kind : str
        The operation: ``"step"``, ``"forward_backward"``, ``"forward"`` or
        ``"optim_step"``. A forward/backward or optimizer-only use of a step
        capture derives its Program with `backward_program` or
        `optimizer_program`.
    count : int
        Examples per run, at least one. Optimizer steps use one.
    prefetch_width : int
        Number of frames in each half of a double-buffered SSD lease.
    """

    template: str
    kind: ProgramKind
    count: int
    prefetch_width: int = 1


@dataclass(frozen=True)
class WorkerTemplates:
    main: TemplateUse
    optimizer: TemplateUse | None


@dataclass(frozen=True)
class TemplateCandidate:
    layout: LayoutCandidate
    workers: Mapping[int, WorkerTemplates]


@dataclass(frozen=True)
class TemplateInventory:
    layouts: PreparedLayouts
    templates: Mapping[str, CaptureTemplate]
    families: Mapping[OperationKey, tuple[TemplateCandidate, ...]]


def _prefetch_width(layouts: PreparedLayouts) -> int:
    # All operations share the same mapped weights. Bound storage independently
    # of gradient accumulation depth, even across a family of different counts.
    return (
        2
        if any(
            len(part) > 1
            for candidates in layouts.families.values()
            for row in candidates
            for part in row.candidate.schedule.partitions
        )
        else 1
    )


def capture_inventory(layouts: PreparedLayouts) -> TemplateInventory:
    """Deduplicate exact captures, never rank ownership or timing scenarios.

    A canonical output layout has one physical buffer per logical partition.
    Counts refer to that one saved form. Optimizer-backed backward uses the same
    step capture as complete updates; optimizer and persistent backward Programs
    are derived later. Forward is captured only when explicitly requested.
    No model, tensor, policy object or GPU is constructed here.
    """
    setup = layouts.setup
    if layouts.captured is not None:
        return _measured_inventory(layouts, capture_inventory(layouts.captured))
    parallelism = setup.context.parallelism
    placement = parallelism.inputs
    assert placement is not None
    templates: dict[str, CaptureTemplate] = {}
    families: dict[OperationKey, tuple[TemplateCandidate, ...]] = {}
    patterns: dict[tuple[Any, ...], RepresentativePattern] = {}
    constructions: dict[tuple[Any, ...], ModelBuild] = {}

    def layout_key(layout: InputLayout) -> tuple[Any, ...]:
        return (
            layout.logical_rank,
            layout.buffer.max_datums,
            tuple(sorted(layout.buffer.fields.items())),
            tuple(sorted(layout.limits.items())),
            layout.datum_outputs,
        )

    unique_layouts = {
        layout_key(binding.inputs.layout): binding.inputs.layout
        for candidates in layouts.families.values()
        for row in candidates
        for binding in row.bindings.values()
    }
    model_family = tuple(unique_layouts[key] for key in sorted(unique_layouts))
    # Shared parameters have one spill lease, even across different saved
    # shapes. Include its capacity in each template's cache identity.
    capacities: dict[str, int] = {}
    for candidates in layouts.families.values():
        for candidate in candidates:
            for entry in candidate.bindings.values():
                for name, hint in entry.inputs.adapter.row_lookups.items():
                    capacities[name] = max(hint.rows, capacities.get(name, 0))

    def remember(binding: OperationBinding, row: LayoutCandidate) -> str:
        build = (
            setup.config.worker_preparation(binding.inputs.layout.logical_rank)
            .cases[row.candidate.case]
            .build
        )
        physical = binding.inputs.layout.buffer
        pattern_key = (
            row.candidate.batch,
            physical.max_datums,
            tuple(sorted(physical.fields.items())),
        )
        if pattern_key not in patterns:
            describe = setup.preset.component.representative
            if describe is None:
                raise ValueError(
                    "preparation preset must declare a representative pattern"
                )
            pattern = describe(setup.context, row.candidate.batch, physical)
            if not isinstance(pattern, RepresentativePattern):
                raise TypeError("preset must return a RepresentativePattern")
            pattern.describe(setup.context.schema, physical)
            patterns[pattern_key] = pattern
        pattern = patterns[pattern_key]
        construction_key = layout_key(binding.inputs.layout)
        if construction_key not in constructions:
            constructions[construction_key] = setup.model.describe_build(
                ModelBuildContext(
                    binding.inputs.layout,
                    model_family,
                    parallelism,
                    gradient_dtype=None
                    if setup.optimizer is None
                    else setup.optimizer.gradient_dtype,
                )
            )
        model_build = constructions[construction_key]
        provenance = {
            "version": 1,
            **({"prefetch_rows": capacities} if capacities else {}),
            "binding": binding.signature(sources=setup.config.component_sources),
            "build": build.to_dict(),
            "model_build": model_build.to_dict(),
            "allocation_invariants": {
                "model": dict(model_build.allocation_invariants),
                "objective": dict(setup.objective.component.allocation_invariants),
                "optimizer": {}
                if setup.optimizer is None
                or binding.contract.key.operation == "forward"
                else dict(setup.optimizer.component.allocation_invariants),
            },
            "policy_sources": {
                key: value.to_dict()
                for key, value in setup.config.policy_sources.items()
            },
            "parallelism": saved_parallelism(parallelism),
            "engine_source": setup.config.engine_source.to_dict(),
            "client_source": setup.config.client_source.to_dict(),
            "optimizer": None
            if setup.config.optimizer is None
            else setup.config.optimizer.to_dict(),
            "optimizer_source": None
            if setup.optimizer is None
            else setup.config.component_sources["optimizer"].to_dict(),
            "optimizer_master_dtype": None
            if setup.optimizer is None or binding.contract.key.operation == "forward"
            else setup.optimizer.master_dtype,
            "scenario": {
                "preset": setup.config.preparation.preset,
                "source": setup.config.preparation.source.to_dict(),
                "typical": dict(setup.context.batches[row.candidate.batch].typical),
                "pattern": pattern.to_dict(),
                "measurement_values": (
                    "captured controls; other inputs use "
                    "core representative value policy"
                ),
            },
        }
        identity = json.dumps(plain(provenance), sort_keys=True, separators=(",", ":"))
        if len(identity.encode()) > 1 << 20:
            raise ValueError("capture template description exceeds 1 MiB")
        key = sha256(identity.encode()).hexdigest()
        templates.setdefault(
            key,
            CaptureTemplate(
                key,
                binding,
                build,
                pattern,
                model_build,
                identity,
                MappingProxyType(capacities),
            ),
        )
        return key

    width = _prefetch_width(layouts) if capacities else 1
    for key, candidates in layouts.families.items():
        family = []
        for row in candidates:
            schedule = row.candidate.schedule
            # Expansion currently repeats a single form within each partition.
            # Refuse an unsupported mixed traversal instead of silently capturing
            # its first buffer or changing collective participation.
            if any(
                not part or any(buffer != part[0] for buffer in part)
                for part in schedule.partitions
            ):
                raise ValueError("capture inventory requires uniform partition forms")
            canonical = PackingSchedule(
                "capture", [[part[0]] for part in schedule.partitions]
            )
            training = key.operation != "forward"
            capture_key = (
                OperationKey("step", key.outputs, key.mode)
                if training and setup.optimizer is not None
                else key
            )
            contract = OperationContract(capture_key, setup.objective)
            outputs = OutputLayout(
                setup.context.schema, contract.outputs, canonical, placement
            )
            workers = {}
            representative_capacities = []
            offset = 0
            for partition, part in enumerate(schedule.partitions):
                for rank in placement.partitions.groups[partition]:
                    binding = OperationBinding(
                        setup.model,
                        contract,
                        row.bindings[offset, rank].inputs,
                        outputs,
                        partition,
                    )
                    main = remember(binding, row)
                    workers[rank] = WorkerTemplates(
                        TemplateUse(main, _kind(key), len(part), width),
                        TemplateUse(main, "optim_step", 1, width)
                        if key.operation == "forward_backward"
                        and setup.optimizer is not None
                        else None,
                    )
                # One logical copy per partition, independent of cooperating
                # workers. Timing samples must obey all actual input limits as
                # well as physical geometry (including unscheduled limits).
                representative_capacities.append(
                    templates[main].representative.capacities(
                        setup.context.schema, part[0]
                    )
                )
                offset += len(part)
            for capacity in setup.context.schema.capacities:
                sizes = [values[capacity.name] for values in representative_capacities]
                total = max(sizes) if capacity.reduction == "max" else sum(sizes)
                if total > number(
                    setup.context.batches[row.candidate.batch].limits[capacity.name],
                    capacity.name,
                ):
                    raise ValueError(f"representative pattern exceeds {capacity.name}")
            family.append(TemplateCandidate(row, MappingProxyType(workers)))
        families[key] = tuple(family)
    return TemplateInventory(
        layouts, MappingProxyType(templates), MappingProxyType(families)
    )


def _measured_inventory(
    layouts: PreparedLayouts, captured: TemplateInventory
) -> TemplateInventory:
    """Repeat exactly the measured rank templates, retaining their full build family."""
    families = {}
    needed = set()
    width = (
        _prefetch_width(layouts)
        if any(t.prefetch_rows for t in captured.templates.values())
        else 1
    )
    for operation, rows in layouts.families.items():
        originals = {
            (r.layout.candidate.batch, r.layout.candidate.case): r
            for r in captured.families[operation]
        }
        selected = []
        for row in rows:
            shape = row.candidate
            assert shape.capture_batch is not None
            workers = {
                rank: replace(
                    worker,
                    main=replace(worker.main, count=shape.count, prefetch_width=width),
                    optimizer=(
                        replace(worker.optimizer, prefetch_width=width)
                        if worker.optimizer is not None
                        else None
                    ),
                )
                for rank, worker in originals[
                    shape.capture_batch, shape.case
                ].workers.items()
            }
            for worker in workers.values():
                needed.add(worker.main.template)
                if worker.optimizer is not None:
                    needed.add(worker.optimizer.template)
            selected.append(TemplateCandidate(row, MappingProxyType(workers)))
        families[operation] = tuple(selected)
    return TemplateInventory(
        layouts,
        MappingProxyType({k: v for k, v in captured.templates.items() if k in needed}),
        MappingProxyType(families),
    )


def _kind(key: OperationKey) -> ProgramKind:
    if key.operation not in ("forward", "forward_backward", "step"):
        raise ValueError("optimizer dependencies are derived from a training template")
    return key.operation


def instantiate_template(
    template: CaptureTemplate, use: TemplateUse, program: Program
) -> Program:
    """Select/derive saved forms on CPU, without capture or kernel compilation."""
    validate_template(template, program)
    if use.template != template.id or type(use.count) is not int or use.count < 1:
        raise ValueError("saved capture differs from the requested template")
    return instantiate_program(use, program)


def instantiate_program(use: TemplateUse, program: Program) -> Program:
    """CPU derivation also used by exported requests, without installed models.

    This is not an execution admission check. The service separately validates
    the capture against its installed component and retained measured bytes.
    """
    from localmotion.planning.training.backward import backward_program
    from localmotion.planning.training.examples import instantiate_examples
    from localmotion.planning.training.operations import optimizer_program

    kind = program.bindings.get("kind")
    if (
        program.bindings.get("preparation_template", {}).get("id") != use.template
        or type(use.count) is not int
        or use.count < 1
    ):
        raise ValueError("saved capture differs from the requested template")
    if use.kind == "optim_step":
        if kind != "step" or use.count != 1:
            raise ValueError("optimizer requires one saved step template")
        # The optimizer shares registered parameters with the backward Plan,
        # including frozen SSD tables that it never reads itself.
        result = optimizer_program(program)
    else:
        if use.kind == "forward_backward" and kind == "step":
            program = backward_program(program)
        elif use.kind != kind:
            raise ValueError("saved template cannot supply the requested operation")
        # Even forward count one uses the grouped ABI expected by service staging
        # and output publication. Core forward Programs keep their original ABI.
        result = instantiate_examples(program, [0] * use.count)
    mapped = result.bindings.get("mapped_prefetch", ())
    if not mapped or use.prefetch_width == 1:
        return result
    # The per-lookup geometry and measured task allocations stay unchanged.
    # Charge the extra host banks before Plan admits a schedule.
    return replace(
        result,
        bindings={**result.bindings, "mapped_prefetch_width": use.prefetch_width},
        alias_groups=tuple(
            replace(a, mapped_cache_bytes=a.mapped_cache_bytes * use.prefetch_width)
            if a.alias_group_id in mapped and a.mapped_cache_bytes is not None
            else a
            for a in result.alias_groups
        ),
    )


def validate_template(template: CaptureTemplate, program: Program) -> None:
    # The signature pins the provider declarations at capture. Their manifests
    # are produced later, when the tasks run on the target during finalization.
    signature = template.signature()
    expected_providers = (
        template.model_build.operator_preparation if is_finalized(program) else ()
    )
    preparations = program.bindings.get("operator_preparation", {}).get("providers", ())
    if (
        program.bindings.get("kind") != template.kind
        or plain(program.bindings.get("preparation_template")) != signature
        or plain(program.bindings.get(MEASUREMENT_SCENARIO)) != signature["scenario"]
        or program.resources != template.model_build.resources
        or plain(program.bindings.get("component_layouts", ()))
        != [value.to_dict() for value in template.model_build.component_layouts]
        or [
            {name: plain(value[name]) for name in ("factory", "options")}
            for value in preparations
        ]
        != [value.to_dict() for value in expected_providers]
    ):
        raise ValueError("saved capture differs from the requested template")
