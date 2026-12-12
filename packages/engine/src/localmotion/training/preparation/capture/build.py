"""Build one resolved capture through installed factories and the existing engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from localmotion.artifacts.component_layouts import attach_component_layouts
from localmotion.artifacts.program import Program
from localmotion.schema import MEASUREMENT_SCENARIO
from localmotion.training.components.registry import Registry
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.operation_build import (
    build_operation,
)
from localmotion.training.preparation.capture.rank_reuse import RankCaptures
from localmotion.training.preparation.capture.representative import (
    representative_inputs,
)
from localmotion.training.preparation.capture.template_cache import (
    load_cached_template_program,
    save_cached_template_program,
    template_cache_key,
)
from localmotion.training.preparation.capture.templates import TemplateInventory
from localmotion.training.preparation.configuration.policies import (
    materialize_build_options,
)


def build_template(
    registry: Registry,
    inventory: TemplateInventory,
    template_id: str,
    *,
    target: str = "cuda",
    rank_map: Mapping[int, int] | None = None,
    finalize: bool = True,
    rank_captures: RankCaptures | None = None,
) -> Program:
    """Capture once per immutable template, with no live training initialization.

    The installed preset supplies a bounded representative pattern for this form.
    Saved provenance describes timing only, not maximum-memory admission.
    Factories run here on meta; inspection and count instantiation stay CPU-only.
    """
    import torch

    setup = inventory.layouts.setup
    template = inventory.templates[template_id]
    cached = None
    cache_key: str | None = None
    if finalize and rank_captures is not None:
        raise ValueError("rank capture sharing requires unfinalized Programs")
    if not finalize:
        cache_key = template_cache_key(
            inventory, template_id, target=target, rank_map=rank_map
        )
        cached = load_cached_template_program(
            cache_key, inventory, template_id, target=target
        )
        if cached is not None and rank_captures is None:
            return cached
    options = materialize_build_options(
        registry, template.build, setup.config.policy_sources
    )
    if template.model_build.grad_dtype is not None:
        options["grad_dtype"] = getattr(torch, template.model_build.grad_dtype)
    with (
        setup.model.capture_context(template.model_build),
        representative_inputs(
            template.binding.inputs,
            template.representative,
            max_bytes=setup.config.execution.max_staging_bytes,
        ) as example,
    ):
        if rank_captures is not None:
            peer = rank_captures.reuse(template, example)
            if peer is not None:
                return peer
            if cached is not None:
                return cached
        if template.kind != "forward":
            options["gradient_destination_rules"] = (
                setup.model.gradient_destination_rules(template.model_build)
            )
        with torch.device("meta"):
            model = setup.model.create(build=template.model_build)
        if template.prefetch_rows:
            model.ssd_prefetch_rows = dict(template.prefetch_rows)
        program = build_operation(
            model,
            template.binding,
            example,
            optimizer=setup.optimizer,
            options={
                **options,
                "resources": template.model_build.resources,
                "operator_preparation": template.model_build.operator_preparation,
                "parallelism": setup.context.parallelism,
                "rank_map": rank_map,
                "target": target,
                "finalize": finalize,
            },
        )
    program = attach_component_layouts(program, template.model_build.component_layouts)
    program = replace(
        program,
        bindings={
            **program.bindings,
            "parameter_summary": setup.parameter_summary_snapshot,
            "preparation_template": template.signature(),
            MEASUREMENT_SCENARIO: template.signature()["scenario"],
        },
    )
    program = replace(
        program,
        bindings={
            **program.bindings,
            "allocation_coverage": allocation_coverage(template, program),
        },
    )
    if cache_key is not None:
        save_cached_template_program(cache_key, program)
    return program
