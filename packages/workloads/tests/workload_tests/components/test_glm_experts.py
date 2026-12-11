"""Public GLM EP description and rank-local native checkpoint initialization."""

from dataclasses import replace

import pytest
import torch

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
from localmotion_client.preparation import BuildCandidates
from localmotion_workloads.models.families import family_module
from localmotion_workloads.models.families.glm.checkpoint import physical_state
from workload_tests.components.test_glm_components import mark_family
from workload_tests.initialization.test_glm53_checkpoint import _write
from workload_tests.initialization.test_pretrained_initialization import fill


def prepared(model, *, grad_dtype="float32"):
    prefix = "layers.*.mlp.experts."
    experts = [prefix + "*_weight"]
    if model.lora.routed_experts == "per_expert":
        experts = [prefix + "*"]
    elif model.lora.routed_experts == "shared_outer":
        experts.extend([prefix + "lora_gate_up_b", prefix + "lora_down_a"])
    registry = load_registry(["localmotion-workloads"])
    setup = resolve_training(
        registry,
        model=model,
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw", precision={"gradient_dtype": grad_dtype}),
        memory=Memory(1, 1),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 128,
                "max_sequence_length": 32,
                "max_sequences": 8,
            }
        ),
        build_candidates=BuildCandidates(
            parallelism=[expert_parallel(2, experts=experts)],
            microbatch_sizes=[32, 64],
        ),
    )
    return setup, capture_inventory(prepare_layouts(setup))


@pytest.mark.parametrize("family", ["glm53", "glm53_flash"])
@pytest.mark.parametrize("storage", ["bf16", "fp8_block"])
@pytest.mark.parametrize("grad_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("layout", ["per_expert", "shared_outer", "none"])
def test_ep_geometry_resources_and_component_ownership_without_live_runtime(
    family, storage, grad_dtype, monkeypatch, layout
):
    from mlops.expert_parallel.lora import parse_signature

    from localmotion.pytorch.representations import tensor_components

    setup, inventory = prepared(
        Model(
            family,
            implementation="mlops_ep",
            config={
                "preset": "tiny",
                "architecture": {"hidden_size": 128, "expert_storage": storage},
            },
            lora=LoRA(16, routed_experts=layout, shared_experts=True),
            initialize=Weights.random(seed=17),
        ),
        grad_dtype=grad_dtype,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("description opened a live device or communicator")

    monkeypatch.setattr(torch.cuda, "current_device", forbidden)
    monkeypatch.setattr(torch.distributed, "get_world_size", forbidden)
    sizes, handles = set(), {}
    for template in inventory.templates.values():
        build = template.model_build
        assert len(build.resources) == 1
        resource = next(iter(build.resources.values()))
        size = resource.options["config"]["tokens_per_rank"]
        sizes.add(size)
        with torch.device("meta"):
            model = setup.model.create(build=build)
        assert all(p.is_meta for p in model.parameters())
        components = {
            (name, path): (parameter, leaf)
            for name, parameter in model.named_parameters()
            for path, leaf in tensor_components(parameter)
            if path
        }
        assert {
            (x.parameter, x.component_path) for x in build.component_layouts
        } == components.keys()
        for component in build.component_layouts:
            parameter, leaf = components[
                (component.parameter, component.component_path)
            ]
            assert leaf.shape == tuple(
                (parameter.shape[a] + b - 1) // b
                for a, b in zip(component.axes, component.blocks, strict=True)
            )
        current = []
        for layer in model.layers:
            if not hasattr(layer.mlp, "experts"):
                continue
            experts = layer.mlp.experts
            assert experts is not None and experts.router_weight is None
            assert experts.gate_up_weight.shape == (2, 256, 128)
            assert experts.config.swiglu_limit == model.config.swiglu_limit
            _, lora = parse_signature(experts.resource_spec)
            assert lora.rank == 16 and lora.gradient_dtype == getattr(torch, grad_dtype)
            assert lora.routed_experts == layout
            assert len(list(experts.lora_parameters())) == (
                0 if layout == "none" else 4
            )
            current.append(experts._handle)
        handles[size] = set(current)
        assert len(handles[size]) == 1
        assert all(
            "lora_" in name for name, p in model.named_parameters() if p.requires_grad
        )
    assert sizes == {32, 64}
    assert handles[32].isdisjoint(handles[64])


@pytest.mark.parametrize("family", ["glm53", "glm53_flash"])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("layout", ["per_expert", "shared_outer"])
def test_native_checkpoint_expert_slices_and_lora_seeds_match_global_loader(
    tmp_path, family, fp8, layout
):
    module = family_module(family, "checkpoint")
    config = family_module(family, "config").Config.tiny(hidden_size=128)
    _write(
        tmp_path,
        fp8_experts=fp8,
        config=config,
        model_type=module.Model,
        name_for=module.source_name,
        prefix=module.GLMCheckpoint.source_prefix.removesuffix("."),
        nested=family == "glm53_flash",
    )
    mark_family(tmp_path, family)
    setup, inventory = prepared(
        Model.from_pretrained(
            str(tmp_path),
            implementation="mlops_ep",
            lora=LoRA(16, routed_experts=layout),
        )
    )
    registry = load_registry(["localmotion-workloads"])
    dense_settings = replace(
        setup.config.model,
        implementation="mlops",
        config={**setup.config.model.config, "implementation": "mlops"},
    )
    dense = registry.resolve_model(dense_settings.name, settings=dense_settings)
    with torch.device("meta"):
        global_model = dense.create()
        local_model = setup.model.create(
            build=next(iter(inventory.templates.values())).model_build
        )
    assert (
        dict(local_model.named_parameters()).keys()
        == dict(global_model.named_parameters()).keys()
    )
    global_values = {}
    description = dense.describe_initialization(
        InitializationContext(
            dense.settings, dense.settings.initialize, setup.context.parallelism, 0
        )
    )
    root = tmp_path / "private"
    root.mkdir()
    runtime = InitializationRuntime(
        root, lambda _: pytest.fail("artifact request"), description.disk_bytes
    )
    with description.open(runtime) as loader:
        for name, tensor in physical_state(global_model).items():
            value = torch.empty(tensor.shape, dtype=tensor.dtype)
            fill(loader, name, value, 4093)
            global_values[name] = value
    for rank in range(2):
        description = setup.model.describe_initialization(
            InitializationContext(
                setup.config.model,
                setup.config.model.initialize,
                setup.context.parallelism,
                rank,
            )
        )
        with description.open(runtime) as loader:
            for name, tensor in physical_state(local_model).items():
                value = torch.empty(tensor.shape, dtype=tensor.dtype)
                fill(loader, name, value, 8191)
                mapped = name
                if mapped not in global_values:
                    mapped = mapped.removesuffix("._data")
                expected = global_values[mapped]
                if ".mlp.experts." in name and expected.shape[0] != 1:
                    expected = expected.chunk(2)[rank]
                assert torch.equal(
                    value.view(torch.uint8), expected.view(torch.uint8)
                ), (rank, name)
    assert not list(root.iterdir())
