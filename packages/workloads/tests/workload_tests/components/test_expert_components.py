"""Installed EP setup reuses the provider, parameter ownership and bounded loader."""

import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from localmotion import Parallelism, ParameterStorage, Replicated
from localmotion.artifacts.tensors import TensorChunk
from localmotion.parallelism import InputFieldPlacement, InputPlacement
from localmotion.training.components import (
    InitializationContext,
    InitializationRuntime,
    load_registry,
)
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import (
    BatchConfig,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    Weights,
)
from localmotion_client.parallelism import expert_parallel
from localmotion_client.preparation import BuildCandidates, PlanningOptions
from localmotion_workloads.components.expert_parallel import ownership

FAMILIES = ("qwen3moe", "qwen35moe", "qwen4moe", "olmoe")


def settings(family, *, grad_dtype="float32"):
    return Model(
        f"localmotion/{family}@1",
        implementation="mlops_ep",
        precision={"grad_dtype": grad_dtype},
        config={
            "architecture": dict(
                n_layers=2,
                d_model=128,
                n_heads=4,
                n_kv_heads=2,
                head_dim=32,
                n_experts=4,
                top_k=2,
                d_ff_expert=128,
                vocab_size=97,
                max_seq_len=8,
            )
        },
        initialize=Weights.random(seed=17),
    )


def prepared(family, *, parallelism=None, grad_dtype="float32", model=None):
    registry = load_registry(["localmotion-workloads"])
    parallelism = ownership(2, 1) if parallelism is None else parallelism
    parallelism = replace(
        parallelism,
        inputs=InputPlacement.independent(
            parallelism.world_size,
            fields=[
                InputFieldPlacement(path)
                for path in (
                    ("inputs", "tokens"),
                    ("loss_inputs", "target_tokens"),
                    ("loss_inputs", "loss_mask"),
                    ("loss_inputs", "weights"),
                    ("loss_inputs", "router_mask"),
                )
            ],
        ),
    )
    setup = resolve_training(
        registry,
        model=settings(family, grad_dtype=grad_dtype) if model is None else model,
        objective=Objective.sum(
            {
                "tokens": Objective("localmotion/cross_entropy@1"),
                "balance": Objective("localmotion/moe_balance@1"),
            },
            weights={"balance": 0.001},
        ),
        global_batch=BatchConfig(
            limits={"token_capacity": 32, "max_sequence_length": 4, "max_sequences": 8}
        ),
        memory=Memory(1, 1),
        optimizer=Optimizer("mlops/adamw@1", precision={"gradient_dtype": grad_dtype}),
        operations={
            "step": ["metrics"],
            "forward_backward": ["metrics"],
            "forward": ["metrics", "logprobs"],
        },
        build_candidates=BuildCandidates(
            parallelism=[parallelism], microbatch_sizes=[8, 16]
        ),
        planning=PlanningOptions(microbatch_counts=[1]),
    )
    return setup, capture_inventory(prepare_layouts(setup))


@pytest.mark.parametrize("adapters", [False, True])
@pytest.mark.parametrize("family", ["qwen35moe", "qwen4moe"])
def test_fp8_placement_preserves_parameters_and_selects_expert_math(family, adapters):
    requested = settings(family)
    architecture = {**requested.config["architecture"], "fp8_checkpoint": True}
    requested = replace(
        requested,
        config={"architecture": architecture},
        lora=LoRA(rank=32, alpha=32) if adapters else None,
        trainable=None if adapters else ("blocks.1.moe.experts.*",),
    )
    prefix = "blocks.*.moe.experts."
    shards = [prefix + "*_weight"]
    if adapters:
        shards.extend([prefix + "lora_gate_up_b", prefix + "lora_down_a"])
    placement = expert_parallel(2, experts=shards)
    setup, inventory = prepared(family, parallelism=placement, model=requested)
    local = replace(requested, implementation="mlops")
    registry = load_registry(["localmotion-workloads"])
    with torch.device("meta"):
        reference = registry.resolve_model(local.name, settings=local).create()
    build = next(iter(inventory.templates.values())).model_build
    model = setup.model.create(build=build)
    assert (
        dict(model.named_parameters()).keys()
        == dict(reference.named_parameters()).keys()
    )
    spec = build.config["expert_options"]
    for i, block in enumerate(model.blocks):
        name = f"blocks.{i}.moe"
        runtime = spec["runtimes"][spec["bindings"][name]]
        precision = runtime["config"]["compute_precision"]
        expected = "fp8_block" if i == 0 or adapters else "bf16"
        assert precision == expected
        assert runtime["config"].get("block_activation_group_size") == (
            128 if expected == "fp8_block" else None
        )
        assert ("lora" in runtime) == adapters
        assert block.moe.experts.gate_up_weight.shape[0] == 2
        formats = {
            layout.encoding
            for layout in build.component_layouts
            if layout.parameter == f"{name}.experts.gate_up_weight"
        }
        assert formats == {
            "mlops/block-fp8@1" if expected == "fp8_block" else "mlops/bf16-compute@1"
        }


@pytest.mark.parametrize("family", FAMILIES)
def test_exact_shapes_have_distinct_resources_and_operations_reuse_them(family):
    setup, inventory = prepared(family)
    resources, uses = {}, {}
    for template in inventory.templates.values():
        build = template.model_build
        assert build.grad_dtype == "float32"
        assert not build.operator_preparation  # No single-device Sonic preparation.
        # Local FP8 operators have their own contracts. This resource serves
        # the BF16 Quack expert-parallel operators at each microbatch size.
        prefix = "torch.ops.mlops_ep_quack_v1."
        assert {
            op.removeprefix(prefix)
            for op in build.allocation_invariants
            if op.startswith(prefix)
        } == {
            "forward.default",
            "backward.default",
            "bf16_forward.default",
            "bf16_backward.default",
        }
        assert len(build.resources) == 1
        name, resource = next(iter(build.resources.items()))
        size = resource.options["config"]["tokens_per_rank"]
        assert size in (8, 16)
        assert build.config["expert_options"] == resource.options
        assert resource.groups == {
            "exchange": setup.context.parallelism.group("all_ranks")
        }
        if size in resources:
            assert resources[size] == resource
        resources[size] = resource
        uses[size] = uses.get(size, 0) + 1
        assert name == f"experts.tokens-{size}"
    assert set(resources) == {8, 16} and all(count > 1 for count in uses.values())
    assert resources[8].options["runtime"] != resources[16].options["runtime"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("grad_dtype", ["float32", "bfloat16"])
def test_model_construction_keeps_state_names_and_uses_matching_resource(
    family, grad_dtype, monkeypatch
):
    from mlops.expert_parallel.quack.registry import resource_handle

    from localmotion.pytorch.representations import tensor_components

    setup, inventory = prepared(family, grad_dtype=grad_dtype)

    def forbidden(*args, **kwargs):
        raise AssertionError("meta construction requested a live GPU/group")

    monkeypatch.setattr(torch.cuda, "current_device", forbidden)
    monkeypatch.setattr(torch.distributed, "get_world_size", forbidden)
    local = replace(settings(family, grad_dtype=grad_dtype), implementation="mlops")
    registry = load_registry(["localmotion-workloads"])
    with torch.device("meta"):
        dense = registry.resolve_model(local.name, settings=local).create()
    dense_names = dict(dense.named_parameters()).keys()
    before, geometries, handles = torch.get_default_dtype(), [], {}
    for template in inventory.templates.values():
        build = template.model_build
        model = setup.model.create(build=build)
        try:
            assert torch.get_default_dtype() == before
            assert all(p.is_meta for p in model.parameters())
            assert model.embed.weight.dtype == torch.bfloat16
            assert dict(model.named_parameters()).keys() == dense_names
            assert (
                dict(model.named_parameters(remove_duplicate=False)).keys()
                == dense_names
            )
            assert model.rotary.cosine.dtype == torch.float32
            geometries.append(
                {n: (tuple(p.shape), p.dtype) for n, p in model.named_parameters()}
            )
            components = {
                (name, path): (parameter, leaf)
                for name, parameter in model.named_parameters()
                for path, leaf in tensor_components(parameter)
                if path
            }
            assert {
                (layout.parameter, layout.component_path)
                for layout in build.component_layouts
            } == components.keys()
            for layout in build.component_layouts:
                parameter, leaf = components[(layout.parameter, layout.component_path)]
                assert leaf.dtype == torch.bfloat16
                assert parameter.dtype == torch.float32
                assert tuple(leaf.shape) == tuple(
                    parameter.shape[a] for a in layout.axes
                )
                assert layout.encoding == "mlops/bf16-compute@1"
            options = build.config["expert_options"]
            size = options["config"]["tokens_per_rank"]
            handles[size] = tuple(block.moe.experts._handle for block in model.blocks)
            assert handles[size] == (resource_handle(options["runtime"]),) * len(
                model.blocks
            )
            assert len({id(b.moe.experts.gate_up_weight) for b in model.blocks}) == len(
                model.blocks
            )
            for block in model.blocks:
                assert block.moe.experts.config.tokens_per_rank == size
                assert block.moe.experts.gate_up_weight.shape == (2, 256, 128)
                assert block.moe.experts.down_weight.shape == (2, 128, 128)
        finally:
            model.close()
    assert all(geometry == geometries[0] for geometry in geometries)
    assert set(handles[8]).isdisjoint(handles[16])


def fill(loader, name, shape, dtype, chunk):
    value = torch.empty(shape, dtype=dtype)
    flat = value.flatten()
    for start in range(0, flat.numel(), chunk):
        loader(
            TensorChunk(name, shape, dtype, start, flat.numel()),
            flat[start : start + chunk],
        )
    return value


@pytest.mark.parametrize("family", FAMILIES)
def test_a_seed_gives_expert_parallel_the_default_implementations_values(family):
    from localmotion_workloads.initialization.decoder import Initialize as Catalog
    from localmotion_workloads.initialization.expert_parallel import Initialize
    from localmotion_workloads.models.catalog import entry

    registry = load_registry(["localmotion-workloads"])
    requested = settings(family)
    architecture = entry(family + "-tiny").config(**requested.config["architecture"])
    experts, hidden, width = (
        architecture.n_experts,
        architecture.d_ff_expert,
        architecture.d_model,
    )
    # The tensors a run without expert parallelism holds, by name and shape.
    dense = replace(requested, implementation="mlops")
    model = registry.resolve_model(dense.name, settings=dense).create()
    shapes = {name: tuple(value.shape) for name, value in model.named_parameters()}
    assert shapes["blocks.0.moe.router.weight"] == (experts, width)
    assert shapes["blocks.0.moe.experts.gate_up_weight"] == (experts, 2 * hidden, width)
    assert shapes["blocks.0.moe.experts.down_weight"] == (experts, width, hidden)
    # What that run loads for a seed, at the layer's payload precision.
    catalog = Catalog(family, architecture, seed=17)
    router_dtype = torch.float32 if family == "olmoe" else torch.bfloat16

    def drawn(name, dtype):
        return fill(catalog, name, shapes[name], torch.float32, 613).to(dtype).float()

    full = {
        "router.weight": drawn("blocks.0.moe.router.weight", router_dtype),
        "experts.gate_up_weight": drawn(
            "blocks.0.moe.experts.gate_up_weight", torch.bfloat16
        ),
        "experts.down_weight": drawn(
            "blocks.0.moe.experts.down_weight", torch.bfloat16
        ),
    }
    # The layer keeps gate row j beside up row j; the bank holds gate rows first.
    gate, up = full["experts.gate_up_weight"].split(hidden, dim=1)
    full["experts.gate_up_weight"] = torch.stack((gate, up), dim=2).flatten(1, 2)
    for ranks in (1, 2, 4):
        local = experts // ranks
        joined = {name: [] for name in full}
        for rank in range(ranks):
            loader = Initialize(
                catalog,
                expert_rank=rank,
                ranks=ranks,
                std=architecture.initializer_range,
                router_dtype=router_dtype,
            )
            for name, shape in (
                ("router.weight", (experts, width)),
                ("experts.gate_up_weight", (local, 2 * hidden, width)),
                ("experts.down_weight", (local, width, hidden)),
            ):
                # Chunks that split rows and experts differently on each rank.
                value = fill(
                    loader,
                    f"blocks.0.moe.{name}",
                    shape,
                    torch.float32,
                    509 + 97 * rank,
                )
                joined[name].append(value)
        for value in joined["router.weight"]:
            torch.testing.assert_close(value, full["router.weight"], rtol=0, atol=0)
        for name in ("experts.gate_up_weight", "experts.down_weight"):
            # However many ranks share the experts, their banks join to the same one.
            torch.testing.assert_close(
                torch.cat(joined[name]), full[name], rtol=0, atol=0
            )


@pytest.mark.parametrize(
    ("family", "permuted"),
    [
        *((family, False) for family in FAMILIES),
        ("qwen3moe", True),
    ],
)
def test_initialization_preserves_replicas_expert_slices_and_payload_masters(
    tmp_path, family, permuted
):
    from localmotion_workloads.initialization.decoder import Initialize as Catalog
    from localmotion_workloads.initialization.expert_parallel import Initialize
    from localmotion_workloads.models.catalog import entry

    registry = load_registry(["localmotion-workloads"])
    requested = settings(family)
    resolved = registry.resolve_model(requested.name, settings=requested)
    architecture = entry(family + "-tiny").config(**requested.config["architecture"])
    runtime = InitializationRuntime(
        tmp_path, lambda _: pytest.fail("unexpected artifact")
    )
    values = []
    layout = ownership(2, 2)
    expert_groups = ((0, 1), (2, 3))
    if permuted:
        layout = expert_parallel(
            4,
            ranks_per_expert_group=2,
            experts=[
                "blocks.*.moe.experts.gate_up_weight",
                "blocks.*.moe.experts.down_weight",
            ],
        )
        expert_groups = ((1, 0), (2, 3))
        layout = replace(
            layout,
            groups={
                **layout.groups,
                "experts": expert_groups,
                "expert_copies": tuple(zip(*expert_groups, strict=True)),
            },
        )
    for rank in range(4):
        context = InitializationContext(
            resolved.settings, resolved.settings.initialize, layout, rank
        )
        described = resolved.describe_initialization(context)
        assert described.chunk_bytes <= described.peak_bytes <= 33 << 20
        expected = Initialize(
            Catalog(family, architecture, seed=17),
            expert_rank=next(
                group.index(rank) for group in expert_groups if rank in group
            ),
            ranks=2,
            std=architecture.initializer_range,
            router_dtype=torch.float32 if family == "olmoe" else torch.bfloat16,
        )
        actual = {}
        with described.open(runtime) as loader:
            for name, shape in (
                ("embed.weight", (97, 128)),
                ("blocks.0.moe.router.weight", (4, 128)),
                ("blocks.0.moe.experts.gate_up_weight", (2, 256, 128)),
                ("blocks.0.moe.experts.down_weight", (2, 128, 128)),
            ):
                # Vary chunk boundaries, including through one expert's rows.
                a = fill(loader, name, shape, torch.float32, 509)
                b = fill(expected, name, shape, torch.float32, 773)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                if name.endswith(("gate_up_weight", "down_weight")):
                    master = fill(loader, "master." + name, shape, torch.float32, 877)
                    payload = fill(loader, name + "._data", shape, torch.bfloat16, 1291)
                    torch.testing.assert_close(a, master, rtol=0, atol=0)
                    torch.testing.assert_close(a, payload.float(), rtol=0, atol=0)
                actual[name] = a
        values.append(actual)
    for name in values[0]:
        for first, second in zip(*expert_groups, strict=True):
            torch.testing.assert_close(
                values[first][name], values[second][name], rtol=0, atol=0
            )
        if name.endswith(("gate_up_weight", "down_weight")):
            assert not torch.equal(values[0][name], values[1][name])
        else:
            torch.testing.assert_close(values[0][name], values[1][name], rtol=0, atol=0)


@pytest.mark.parametrize("family", FAMILIES)
def test_unsupported_ep_modes_fail_before_construction(family):
    registry = load_registry(["localmotion-workloads"])
    requested = settings(family)
    for model in (
        replace(requested, precision={"compute_dtype": "float32"}),
        replace(requested, lora=LoRA(2)),
    ):
        with pytest.raises(ValueError, match="EP"):
            registry.resolve_model(model.name, settings=model)
    resolved = registry.resolve_model(requested.name, settings=requested)
    with pytest.raises(ValueError, match="ModelBuild"):
        resolved.create()


@pytest.mark.parametrize(
    "parallelism",
    [
        Parallelism.dp(ranks_per_replica=2, min_shard_bytes=0),
        replace(ownership(2, 1), parameter_storage={}),
        replace(
            ownership(2, 1),
            parameter_placements={"blocks.*.moe.experts.*weight": Replicated()},
        ),
        replace(
            ownership(2, 1),
            parameter_storage={
                "blocks.*.moe.experts.*weight": ParameterStorage(group="all_ranks")
            },
        ),
    ],
)
def test_wrong_expert_ownership_fails_during_cpu_description(parallelism):
    with pytest.raises(ValueError, match=r"Quack EP|expert .*storage"):
        prepared("qwen3moe", parallelism=parallelism)


def test_ep_inventory_does_not_import_torch_providers_or_recipes():
    code = """
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if 'recipes' in name or '.implementations.' in name:
            raise AssertionError('CPU description imported '+name)
sys.meta_path.insert(0, Guard())
from localmotion.training.components import load_registry
from localmotion.training.preparation.setup import resolve_training
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion_client import *
from localmotion_client.preparation import BuildCandidates, PlanningOptions
from localmotion.parallelism import InputFieldPlacement, InputPlacement
from dataclasses import replace
from localmotion_workloads.components.expert_parallel import ownership
registry = load_registry(['localmotion-workloads'])
fields = [InputFieldPlacement(p) for p in (
    ('inputs', 'tokens'), ('loss_inputs', 'target_tokens'),
    ('loss_inputs', 'loss_mask'), ('loss_inputs', 'weights'))]
layout = replace(ownership(2, 1), inputs=InputPlacement.independent(2, fields=fields))
for family in ('qwen3moe', 'qwen35moe', 'olmoe'):
    setup = resolve_training(registry,
        model=Model('localmotion/'+family+'@1', implementation='mlops_ep',
                    initialize=Weights.random(seed=17)),
        objective=Objective('localmotion/cross_entropy@1'),
        memory=Memory(1, 1), optimizer=Optimizer('mlops/adamw@1'),
        operations={'step': ['metrics'], 'forward_backward': ['metrics']},
        global_batch=BatchConfig(limits={'token_capacity': 32, 'max_sequence_length': 4,
                                  'max_sequences': 8}),
        build_candidates=BuildCandidates(
            microbatch_sizes=[8, 16], parallelism=[layout]),
        planning=PlanningOptions(microbatch_counts=[1]))
    assert capture_inventory(prepare_layouts(setup)).templates
assert not any(n in sys.modules for n in
    ('torch', 'mlops', 'triton', 'moonep', 'quack', 'sonicmoe', 'fla', 'pynvml'))
print('portable')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "portable"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("layout", ["shared_outer", "per_expert", "none"])
def test_routed_factor_ownership(family, layout):
    requested = replace(settings(family), lora=LoRA(rank=16, routed_experts=layout))
    banks = "blocks.*.moe.experts."
    shards = [banks + "*_weight"]
    if layout == "shared_outer":
        shards.extend([banks + "lora_gate_up_b", banks + "lora_down_a"])
    elif layout == "per_expert":
        shards.append(banks + "lora_*")
    parallelism = expert_parallel(2, experts=shards)
    setup, inventory = prepared(family, parallelism=parallelism, model=requested)
    build = next(iter(inventory.templates.values())).model_build
    model = setup.model.create(build=build)
    weights = dict(model.named_parameters())
    prefix = "blocks.0.moe.experts."
    assert weights[prefix + "gate_up_weight"].shape[0] == 2
    if layout == "none":
        assert not any(key.startswith(prefix + "lora") for key in weights)
    else:
        outer = 1 if layout == "shared_outer" else 2
        for name, width in (
            ("gate_up_a", outer),
            ("gate_up_b", 2),
            ("down_a", 2),
            ("down_b", outer),
        ):
            value = weights[prefix + "lora_" + name]
            assert value.shape[0] == width and value.requires_grad


def test_ep_rejects_sharding_shared_outer_factors():
    family = "qwen4moe"
    requested = replace(settings(family), lora=LoRA(rank=16))
    with pytest.raises(ValueError, match="replicated outer factors"):
        prepared(
            family,
            parallelism=expert_parallel(2, experts=["blocks.*.moe.experts.*"]),
            model=requested,
        )
