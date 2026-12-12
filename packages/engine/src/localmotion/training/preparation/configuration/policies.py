"""Resolve portable policy references, then construct only at the build boundary."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, cast

from localmotion.training.components.policies import PolicyKind
from localmotion.training.components.registry import Registry
from localmotion_client.preparation import BuildOptions, Policy
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.preparation import ResolvedPreparation

_PARAMETER_OPTIONS = {"mapped_parameters", "sparse_gradient_rows", "ssd_cache_rows"}


def resolve_build_policies(
    registry: Registry,
    preparation: ResolvedPreparation,
    *,
    sources: Mapping[str, ComponentSource] | None = None,
    check_sources: bool = True,
) -> tuple[ResolvedPreparation, Mapping[str, ComponentSource]]:
    """Pin every installed policy, preserving explicit None and case ordering."""
    used: dict[str, ComponentSource] = {}
    cases = []
    for case in preparation.cases:
        values: dict[str, Any] = {}
        for name, value in case.build.to_dict().items():
            if name in _PARAMETER_OPTIONS:
                values[name] = value
                continue
            if value is None:
                values[name] = None
                continue
            policy = Policy.from_dict(value)
            if sources is not None and policy.name not in sources:
                raise ValueError(
                    f"saved preparation is missing policy source: {policy.name}"
                )
            resolved = registry.resolve_policy(
                policy.name,
                kind=cast(PolicyKind, name),
                config=policy.config,
                source=sources[policy.name]
                if sources is not None and check_sources
                else None,
            )
            if sources is not None and resolved.config != policy.config:
                raise ValueError("policy defaults changed from the saved configuration")
            used[policy.name] = resolved.source
            values[name] = Policy(policy.name, resolved.config).to_dict()
        cases.append(replace(case, build=BuildOptions.from_dict(values)))
    if sources is not None and sources.keys() != used.keys():
        raise ValueError("saved preparation contains unreferenced policy sources")
    return replace(preparation, cases=cases), MappingProxyType(used)


def materialize_build_options(
    registry: Registry,
    options: BuildOptions,
    sources: Mapping[str, ComponentSource],
) -> dict[str, Any]:
    """Use ordinary engine policy objects; no Python is decoded from requests."""
    if set(options.values) - _PARAMETER_OPTIONS != {
        "partition",
        "chunking",
        "graph_pair_policy",
    }:
        raise ValueError("materialize only completely resolved build options")
    result: dict[str, Any] = {}
    for name, value in options.to_dict().items():
        if name in _PARAMETER_OPTIONS:
            result[name] = value
            continue
        if value is None:
            if name == "partition":
                raise ValueError("partition requires an installed policy")
            result[name] = None
            continue
        policy = Policy.from_dict(value)
        if policy.name not in sources:
            raise ValueError(f"missing policy source: {policy.name}")
        resolved = registry.resolve_policy(
            policy.name,
            kind=cast(PolicyKind, name),
            config=policy.config,
            source=sources[policy.name],
        )
        if resolved.config != policy.config:
            raise ValueError("policy configuration is not fully resolved")
        result[name] = resolved.create()
    return result
