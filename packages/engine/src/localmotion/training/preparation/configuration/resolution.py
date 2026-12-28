"""Resolve preset overrides and expand complete build cases on CPU."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import product
from math import prod
from typing import Any, Literal

from localmotion.planning.memory_search.algorithm import SearchOptions
from localmotion.training.components.preparation import (
    PreparationContext,
    ResolvedPreparationComponent,
)
from localmotion_client._records import integer, plain
from localmotion_client.config.preparation import PresetDefaults
from localmotion_client.preparation import (
    BuildCase,
    BuildOptions,
    MeasurementConfig,
    PlanningOptions,
    Policy,
)
from localmotion_client.protocol.preparation import ResolvedPreparation

type Origin = Literal["explicit", "preset", "engine_default"]


def _search(values: Mapping[str, Any] | None) -> dict[str, Any]:
    if values is None:
        return SearchOptions().to_dict()
    # Core decoding checks required keys; additionally reject ignored extras at
    # every record level before using it as an exact resolved configuration.
    restored = SearchOptions.from_dict(values, "preparation.planning.search")
    result = restored.to_dict()
    if plain(values) != result:
        raise ValueError(
            "search settings differ from the complete core SearchOptions record"
        )
    return result


def planning_search_options(
    search: SearchOptions, options: PlanningOptions
) -> SearchOptions:
    """Apply the requested save/recompute choices to the existing search."""
    if options.recompute_fractions is None and options.tail_save_counts is None:
        return search
    from localmotion.planning.memory_search.algorithms.pressurefit import (
        PressureFit,
        PressureFitOptions,
    )

    algorithm = search.resolved_algorithm
    if not isinstance(algorithm, PressureFit):
        raise ValueError("recompute_fractions and tail_save_counts require PressureFit")
    record = algorithm.options.to_dict()
    if options.recompute_fractions is not None:
        record["resolution_options"] = options.recompute_fractions
    if options.tail_save_counts is not None:
        record["tail_save_counts"] = options.tail_save_counts
    return replace(search, algorithm=PressureFit(PressureFitOptions.from_dict(record)))


def resolve_preparation(
    installed: ResolvedPreparationComponent,
    context: PreparationContext,
    requested: PresetDefaults | None = None,
    *,
    max_build_cases: int = 256,
) -> ResolvedPreparation:
    integer(max_build_cases, "max_build_cases", minimum=1)
    supplied = requested or PresetDefaults()
    preset = installed.component.defaults(replace(context, requested=supplied))
    if not isinstance(preset, PresetDefaults):
        raise TypeError("installed preparation defaults must return PresetDefaults")
    if supplied.preset is not None and supplied.preset != installed.component.id:
        raise ValueError("requested preset differs from its resolved component")
    if preset.preset is not None and preset.preset != installed.component.id:
        raise ValueError("installed preset defaults name another component")
    origins: dict[str, Origin] = {}
    defaults: dict[str, Any] = {
        "partition": Policy("localmotion/partition@1", {"mode": "auto"}).to_dict(),
        "chunking": None,
        "graph_pair_policy": None,
    }
    fixed = dict(defaults)
    for name in fixed:
        origins[f"build.{name}"] = "engine_default"
    for source, settings in (("preset", preset.build), ("explicit", supplied.build)):
        fixed.update(settings.to_dict())
        for name in settings.values:
            origins[f"build.{name}"] = source  # type: ignore[assignment]

    requested_cases = supplied.candidates.cases
    preset_cases = preset.candidates.cases
    axes = ("microbatch_sizes", "partitioning", "chunking", "graph_pair_policies")
    if (
        preset_cases is not None
        and requested_cases is None
        and any(getattr(supplied.candidates, axis) is not None for axis in axes)
    ):
        raise ValueError("a coupled-case preset requires complete case overrides")
    complete = requested_cases if requested_cases is not None else preset_cases
    cases: list[BuildCase] = []
    if complete is not None:
        if len(complete) > max_build_cases:
            raise ValueError(
                f"build-case expansion exceeds configured limit {max_build_cases}"
            )
        origin: Origin = "explicit" if requested_cases is not None else "preset"
        origins["candidates.cases"] = origin
        for index, case in enumerate(complete):
            origins[f"cases.{index}.microbatch_size"] = origin
            # A fixed explicit choice overrides a preset case, while an explicit
            # complete case overrides a preset fixed choice. Client records have
            # already rejected overlapping choices within the explicit layer.
            merged = {**fixed, **case.build.to_dict()}
            if requested_cases is None:
                merged.update(supplied.build.to_dict())
            cases.append(replace(case, build=BuildOptions.from_dict(merged)))
            for name in defaults:
                origins[f"cases.{index}.{name}"] = (
                    "explicit"
                    if name in supplied.build.values
                    else origin
                    if name in case.build.values
                    else origins[f"build.{name}"]
                )
    else:
        choices: list[tuple[Any, ...]] = []
        for axis, option in (
            ("microbatch_sizes", None),
            ("partitioning", "partition"),
            ("chunking", "chunking"),
            ("graph_pair_policies", "graph_pair_policy"),
        ):
            explicit, inherited = (
                getattr(supplied.candidates, axis),
                getattr(preset.candidates, axis),
            )
            if explicit is not None:
                values, origin = tuple(explicit), "explicit"
            elif option is not None and option in supplied.build.values:
                values, origin = (fixed[option],), "explicit"
            elif inherited is not None:
                values, origin = tuple(inherited), "preset"
            elif option is not None:
                values, origin = (fixed[option],), origins[f"build.{option}"]
            else:
                raise ValueError("preset or request must specify microbatch sizes")
            if axis != "partitioning" or explicit is not None or inherited is not None:
                origins[f"candidates.{axis}"] = origin
            choices.append(values)
        if prod(map(len, choices)) > max_build_cases:
            raise ValueError(
                f"build-case expansion exceeds configured limit {max_build_cases}"
            )
        for size, partition, chunking, graph_pair in product(*choices):
            index = len(cases)
            origins[f"cases.{index}.microbatch_size"] = origins[
                "candidates.microbatch_sizes"
            ]
            origins[f"cases.{index}.partition"] = origins.get(
                "candidates.partitioning", origins["build.partition"]
            )
            origins[f"cases.{index}.chunking"] = origins["candidates.chunking"]
            origins[f"cases.{index}.graph_pair_policy"] = origins[
                "candidates.graph_pair_policies"
            ]
            cases.append(
                BuildCase(
                    size,
                    BuildOptions.from_dict(
                        {
                            **fixed,
                            "partition": partition,
                            "chunking": chunking,
                            "graph_pair_policy": graph_pair,
                        }
                    ),
                )
            )
    slot_default = installed.component.default_max_datums
    if slot_default is not None:
        for index, case in enumerate(cases):
            if (
                case.max_datums is None
                and (slots := slot_default(context, case)) is not None
            ):
                cases[index] = replace(case, max_datums=slots)
                origins[f"cases.{index}.max_datums"] = "preset"
    if any(case.build.values["partition"] is None for case in cases):
        raise ValueError(
            "partition requires an installed policy; None is not a partition policy"
        )
    if any(case in cases[:index] for index, case in enumerate(cases)):
        raise ValueError("resolved build cases collide after fixed overrides")

    planning: dict[str, Any] = {}
    for name, fallback in (
        ("microbatch_counts", (1,)),
        ("search", None),
        ("workers", 0),
    ):
        explicit, inherited = (
            getattr(supplied.planning, name),
            getattr(preset.planning, name),
        )
        value: Any
        value, origin = (
            (explicit, "explicit")
            if explicit is not None
            else (inherited, "preset")
            if inherited is not None
            else (fallback, "engine_default")
        )
        planning[name] = _search(value) if name == "search" else value
        origins[f"planning.{name}"] = origin
    if (
        supplied.planning.communication is not None
        or preset.planning.communication is not None
    ):
        planning["communication"] = (
            supplied.planning.communication or preset.planning.communication
        )
        origins["planning.communication"] = (
            "explicit" if supplied.planning.communication else "preset"
        )
    # A complete explicit search supersedes the preset's search controls.
    overrides = {}
    for name in ("recompute_fractions", "tail_save_counts"):
        value = getattr(supplied.planning, name)
        if value is not None:
            overrides[name] = value
            origins["planning.search"] = "explicit"
        elif (
            supplied.planning.search is None
            and getattr(preset.planning, name) is not None
        ):
            overrides[name] = getattr(preset.planning, name)
            if origins["planning.search"] == "engine_default":
                origins["planning.search"] = "preset"
    if overrides:
        planning["search"] = planning_search_options(
            SearchOptions.from_dict(planning["search"], "planning.search"),
            PlanningOptions(**overrides),
        ).to_dict()
    measurement, origin = (
        (supplied.measurement, "explicit")
        if supplied.measurement is not None
        else (preset.measurement, "preset")
        if preset.measurement is not None
        else (MeasurementConfig(), "engine_default")
    )
    origins["measurement"] = origin
    headroom, origin = (
        (supplied.external_headroom_bytes, "explicit")
        if supplied.external_headroom_bytes is not None
        else (preset.external_headroom_bytes, "preset")
        if preset.external_headroom_bytes is not None
        else (512 << 20, "engine_default")
    )
    origins["external_headroom_bytes"] = origin
    # Reuse identities are caller input, never a server-local cache path hidden
    # in a default. A preset may only describe repeatable phase choices.
    if preset.reuse:
        raise ValueError("installed presets cannot supply artifact reuse identities")
    return ResolvedPreparation(
        installed.component.id,
        installed.source,
        cases,
        measurement,
        PlanningOptions(**planning),
        origins,
        supplied.reuse,
        headroom,
    )
