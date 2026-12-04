"""Installed MoE builds retain provider preparation and exact source dependencies."""

import pytest

from localmotion.artifacts.program import Program
from localmotion.ir import DeviceSpec
from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion_workloads.components import moe_provider, source
from workload_tests.components.test_moe_components import FAMILIES, prepared


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_prepared_moe_family_retains_provider_lifecycle_and_allocation_scope(
    family, dtype, monkeypatch
):
    import torch
    from mlops.operator_metadata import operator_preparations

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *a, **kw: pytest.fail("device discovery during CPU description"),
    )
    _, _, layouts = prepared(family, dtype=dtype, lora=True)
    templates = capture_inventory(layouts).templates
    available = {
        item.factory: dict(item.options)
        for item in operator_preparations(dtype=getattr(torch, dtype))
    }
    for template in templates.values():
        build = template.model_build
        assert len(build.operator_preparation) == (dtype == "bfloat16")
        for item in build.operator_preparation:
            assert dict(item.options) == available[item.factory]
        # Exercise the actual bound-task check before reserving a GPU. This
        # description-only Program isolates preparation activation from kernels.
        program = Program(
            devices=(DeviceSpec("rank0"),),
            alias_groups=(),
            objects=(),
            tasks=(),
            task_definitions=(),
            bindings={
                "operator_preparation": {
                    "providers": [item.to_dict() for item in build.operator_preparation]
                }
            },
        )
        proof = allocation_coverage(template, program)
        assert proof["preparations"] == {
            item.factory: build.allocation_invariants[item.factory]
            for item in build.operator_preparation
        }
        sonic = {
            name: contract
            for name, contract in build.allocation_invariants.items()
            if "sonicmoe" in name
        }
        if dtype == "bfloat16":
            assert sonic == {
                **moe_provider.SONIC_CONTRACTS,
                **moe_provider.DESTINATION_CONTRACTS,
            }
        else:
            assert not sonic


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "dtype,lora", [("bfloat16", True), ("float32", True), ("bfloat16", False)]
)
def test_destination_rules_reuse_provider_eligibility_and_exact_allocation_contracts(
    family, dtype, lora, monkeypatch
):
    import torch

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *a, **kw: pytest.fail("device discovery while resolving contracts"),
    )
    _, setup, layouts = prepared(family, dtype=dtype, lora=lora)
    template = next(iter(capture_inventory(layouts).templates.values()))
    rules = setup.model.gradient_destination_rules(template.model_build)
    if dtype != "bfloat16" or not lora:
        assert not rules
        return
    assert {"torch.ops." + item.replacement for item in rules} == set(
        moe_provider.DESTINATION_CONTRACTS
    )
    for item in rules:
        assert item.version == 1 and item.output_indices == (1, 2, 3)
        assert item.mapper is not None
        assert "torch.ops." + item.target in moe_provider.SONIC_CONTRACTS
        name = "torch.ops." + item.replacement
        assert (
            template.model_build.allocation_invariants[name]
            == (moe_provider.DESTINATION_CONTRACTS[name])
        )


@pytest.mark.parametrize("provider", moe_provider.PROVIDERS)
def test_provider_changes_invalidate_each_supplied_moe_component(provider, monkeypatch):
    changed = False

    def digest(name):
        return (name + ("changed" if changed and name == provider else "")).encode()

    monkeypatch.setattr(source, "_provider_digest", digest)

    def identities():
        registry = load_registry(["localmotion-workloads"])
        return {
            family: registry.resolve_model(f"localmotion/{family}@1").source
            for family in FAMILIES
        }

    before = identities()
    changed = True
    after = identities()
    assert all(before[family] != after[family] for family in FAMILIES)


@pytest.mark.parametrize("budget", [0.0, 1.0])
def test_sonicmoe_saves_or_replays_only_the_up_projection(budget):
    import torch
    from mlops.providers.sonicmoe import moe_composed
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from localmotion.pytorch.capture.aot import capture_graph_pair

    def stage(*args):
        return moe_composed.apply(*args, top_k=2, routing_mode="softmax_then_topk")[0]

    with FakeTensorMode():
        inputs = tuple(
            torch.empty(shape, dtype=dtype, requires_grad=True)
            for shape, dtype in (
                ((32, 64), torch.bfloat16),
                ((32, 64), torch.bfloat16),
                ((8, 64), torch.float32),
                ((8, 80, 64), torch.bfloat16),
                ((8, 64, 40), torch.bfloat16),
            )
        )
        pair = capture_graph_pair(
            make_fx(stage)(*inputs),
            inputs,
            original_output=stage(*inputs),
            memory_budget=budget,
        )
    ops = torch.ops.mlops
    up = ops.moe_sonicmoe_prepare_activated_fwd.default
    down = ops.moe_sonicmoe_finish_fwd.default
    forward = [n.target for n in pair.forward.graph_module.graph.nodes]
    backward = [n.target for n in pair.backward.graph_module.graph.nodes]
    assert forward.count(up) == forward.count(down) == 1
    assert backward.count(up) == int(budget == 0.0)
    assert down not in backward
    assert backward.count(ops.moe_sonicmoe_finish_bwd.default) == 1
    assert backward.count(ops.moe_sonicmoe_prepare_bwd.default) == 1
