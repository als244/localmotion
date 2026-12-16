"""Portable supplied expert resources; provider objects belong to workers."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from fnmatch import fnmatchcase
from math import isfinite

from localmotion import Parallelism, ParameterStorage, Replicated, Resource, Sharded
from localmotion.parallelism.selectors import select
from localmotion.training.components import ComponentLayout, ModelBuild
from localmotion_client._records import plain
from localmotion_workloads.integrations import EXPERT_RESOURCE_FACTORY

from .expert_allocations import CONTRACTS as EXPERT_CONTRACTS
from .moe_allocations import CONTRACTS


def runtime_name(tokens):
    return f"experts.tokens-{tokens}"


def layout_implementation(parallelism):
    """Choose the expert provider when a decoder computes on local expert matrices."""
    # Layout resolution precedes construction of the model. Use the declared
    # expert selectors even when the first few layers are dense or the model
    # uses a different module prefix. Ownership validates the complete banks.
    if any(
        isinstance(placement, Sharded) and ".experts." in pattern
        for pattern, placement in parallelism.parameter_placements.items()
    ):
        return "mlops_ep"
    # Broad selectors such as "*.gate_up_weight" can also cover the banks.
    for projection in ("gate_up_weight", "down_weight"):
        placement = select(
            (f"blocks.0.moe.experts.{projection}",),
            parallelism.parameter_placements,
            parallelism.default_parameter_placement,
        )
        if isinstance(placement, Sharded):
            return "mlops_ep"
    return None


def describe(config, family, parallelism, tokens, *, grad_dtype):
    """Declare the existing shared Quack buffer without Torch or a live group.

    Only explicit workload choices are serialized. The worker constructs the
    provider's own configuration, retaining its defaults and ABI validation.
    Tokens name the exact physical input shape, including scheduled padding.
    """
    if family not in {"qwen3moe", "qwen35moe", "qwen4moe", "olmoe"}:
        raise ValueError("unsupported expert-parallel model family")
    if grad_dtype not in {"float32", "bfloat16"}:
        raise ValueError("expert gradients must be float32 or bfloat16")
    for name, value in (
        ("tokens", tokens),
        ("layers", config.n_layers),
        ("experts", config.n_experts),
        ("top_k", config.top_k),
        ("model width", config.d_model),
        ("expert width", config.d_ff_expert),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"expert {name} must be a positive integer")
    exchange = validate_ownership(config, parallelism)
    ranks = exchange.size
    if not 2 <= ranks <= 128 or config.n_experts % ranks:
        raise ValueError("expert count must divide evenly over 2..128 ranks")
    if config.top_k > min(32, config.n_experts):
        raise ValueError("expert top_k must not exceed min(32, experts)")
    if config.d_model % 128 or config.d_ff_expert % 128:
        raise ValueError("expert feature/hidden widths must be multiples of 128")
    std = getattr(config, "initializer_range", 0.02)
    if type(std) not in (int, float) or not isfinite(std) or std <= 0:
        raise ValueError("expert initializer range must be finite and positive")
    settings = {
        "ep_size": ranks,
        "num_experts": config.n_experts,
        "top_k": config.top_k,
        "model_dim": config.d_model,
        "expert_hidden_dim": config.d_ff_expert,
        "tokens_per_rank": tokens,
        "router_dtype": "float32" if family == "olmoe" else "bfloat16",
        "router_weight_grad_dtype": "float32" if family == "olmoe" else grad_dtype,
        "weight_grad_dtype": grad_dtype,
        "renormalize_topk": family != "olmoe",
        "share_expert_banks": True,
        "init_std": std,
        "gemm_tuned": False,
    }
    return Resource(
        EXPERT_RESOURCE_FACTORY,
        {
            "config": settings,
            "runtime": runtime_name(tokens),
        },
        {"exchange": exchange},
    )


def ownership(ranks, num_replicas):
    experts = (
        "blocks.*.moe.experts.gate_up_weight",
        "blocks.*.moe.experts.down_weight",
    )
    return Parallelism(
        ranks_per_replica=ranks,
        num_replicas=num_replicas,
        groups={
            "all_ranks": (tuple(range(ranks)),),
            "local": tuple((rank,) for rank in range(ranks)),
        },
        default_parameter_storage=ParameterStorage(
            group="all_ranks",
            compute_weights="replicated",
            gradients="replicated",
            optimizer="sharded",
        ),
        parameter_placements={name: Sharded("all_ranks", 0) for name in experts},
        parameter_storage={name: ParameterStorage(group="local") for name in experts},
    )


def validate(config):
    if config.implementation == "mlops_ep":
        if config.compute_dtype != "bfloat16":
            raise ValueError("Quack EP requires BF16 compute")
        if config.lora is not None:
            if not config.expert_lora:
                raise ValueError("the installed EP components support full training")
            if config.lora_dtype != "bfloat16" or config.lora["rank"] % 16:
                targets = _lora_targets(config, config.family)
                if any(
                    fnmatchcase(f"blocks.{layer}.moe", pattern)
                    for layer in range(config.architecture["n_layers"])
                    for pattern in targets
                ):
                    raise ValueError(
                        "EP expert LoRA requires BF16 factors and rank divisible by 16"
                    )
    elif config.expert_options is not None:
        raise ValueError("expert resource settings require the mlops_ep implementation")


def validate_ownership(architecture, parallelism):
    return validate_parameters(
        parallelism,
        (
            f"blocks.{layer}.moe.experts.{projection}"
            for layer in range(architecture.n_layers)
            for projection in ("gate_up_weight", "down_weight")
        ),
    )


def validate_parameters(parallelism, names):
    if parallelism.default_parameter_placement != Replicated():
        raise ValueError("Quack EP requires replicated dense model parameters")
    exchange = None
    for name in names:
        placement = select(
            (name,),
            parallelism.parameter_placements,
            parallelism.default_parameter_placement,
        )
        if not isinstance(placement, Sharded) or placement.dim != 0:
            raise ValueError(f"{name}: Quack EP requires expert-axis sharding")
        group = parallelism.group(placement.group)
        if exchange is not None and group.groups != exchange.groups:
            raise ValueError(f"{name}: expert banks must share one exchange layout")
        exchange = group
        storage = select(
            (name,), parallelism.parameter_storage, ParameterStorage()
        ).inherit(parallelism.default_parameter_storage)
        for component in ("compute_weights", "gradients", "optimizer"):
            if getattr(storage, component) == "sharded":
                for members in parallelism.group(storage.group_for(component)).groups:
                    if len({exchange.index(rank) for rank in members}) != 1:
                        raise ValueError(
                            f"{name}: expert {component} storage group crosses "
                            "logical expert slices"
                        )
    if exchange is None:
        raise ValueError("Quack EP requires an expert bank")
    return exchange


def sharded_factors(parallelism, module, layout):
    """Only factors indexed by expert are sharded over the exchange group."""
    from localmotion_workloads.lora.routed import FACTORS

    if layout == "none":
        return ()
    names = []
    for factor in FACTORS:
        name = f"{module}.experts.{factor}"
        if layout == "shared_outer" and factor in ("lora_gate_up_a", "lora_down_b"):
            placement = select(
                (name,),
                parallelism.parameter_placements,
                parallelism.default_parameter_placement,
            )
            if not isinstance(placement, Replicated):
                raise ValueError(
                    f"{name}: shared_outer requires replicated outer factors. "
                    "Shard only gate_up_weight, down_weight, lora_gate_up_b "
                    "and lora_down_a."
                )
        else:
            names.append(name)
    return tuple(names)


def build(config, architecture, family, context):
    """Bind each exact physical size to the existing named resource lifetime.

    Quack validates exact input rows, not a maximum capacity. Different prepared
    sizes therefore have distinct handles/resources, included in joint admission;
    repeated operations at the same size reuse the same resource description.
    Parameter names and logical ownership are independent of those handles.
    """
    (tokens,) = context.layout.local_shape(("inputs", "tokens"))
    resource = describe(
        architecture, family, context.parallelism, tokens, grad_dtype=config.grad_dtype
    )
    native = getattr(config, "native_expert_banks", ())
    if native or config.lora is not None:
        return _projection_resources(
            config, architecture, family, context, tokens, resource, native
        )
    options = plain(resource.options)
    return ModelBuild(
        {**asdict(config), "expert_options": options},
        resources={options["runtime"]: resource},
        grad_dtype=config.grad_dtype,
        # No Sonic preparation is attached to Quack EP. Its resource owns fixed
        # GEMM choices; the exact BF16 calls have separate allocation contracts.
        allocation_invariants={**CONTRACTS, **EXPERT_CONTRACTS},
        component_layouts=component_layouts(architecture, family, config.grad_dtype),
    )


def _projection_resources(
    config, architecture, family, context, tokens, resource, native
):
    base = plain(resource.options)["config"]
    descriptors, bindings = {}, {}
    patterns = _lora_targets(config, family)
    for index in range(architecture.n_layers):
        module = f"blocks.{index}.moe"
        banks = tuple(
            f"{module}.experts.{bank}" for bank in ("gate_up_weight", "down_weight")
        )
        encoded = tuple(name in native for name in banks)
        if encoded[0] != encoded[1]:
            raise ValueError(
                "EP requires both expert banks in a layer to share compute precision"
            )
        precision = "fp8_block" if encoded[0] else "bf16"
        spec = dict(base, compute_precision=precision)
        if encoded[0]:
            spec["block_activation_group_size"] = config.block_activation_group_size
        adapted = any(fnmatchcase(module, pattern) for pattern in patterns)
        name = f"{runtime_name(tokens)}.{precision}" + (".lora" if adapted else "")
        binding = {"config": spec}
        if adapted:
            binding["lora"] = {key: config.lora[key] for key in ("rank", "alpha")}
            binding["lora"]["gradient_dtype"] = config.grad_dtype
            layout = config.lora["routed_experts"]
            binding["lora"]["routed_experts"] = layout
            factor_names = sharded_factors(context.parallelism, module, layout)
            validate_parameters(context.parallelism, (*banks, *factor_names))
        descriptors[name], bindings[module] = binding, name
    layouts = _bf16_layouts(config, architecture, family)
    options = {"runtimes": descriptors, "bindings": bindings}
    return ModelBuild(
        {**asdict(config), "expert_options": options},
        resources={
            runtime_name(tokens): Resource(
                EXPERT_RESOURCE_FACTORY, {"runtimes": descriptors}, resource.groups
            )
        },
        component_layouts=tuple(layouts),
        grad_dtype=config.grad_dtype,
        allocation_invariants={
            **CONTRACTS,
            **EXPERT_CONTRACTS,
            **{
                f"torch.ops.mlops_ep_quack_lora.{operator}.default": (
                    "localmotion/quack-ep-lora-allocation@1"
                )
                for operator in (
                    "forward",
                    "backward",
                    "physical_forward",
                    "physical_backward",
                )
            },
            **{
                f"torch.ops.mlops_ep_quack_v1.{operator}.default": (
                    "mlops/quack-ep-block-fp8@1"
                )
                for operator in ("fp8_forward", "fp8_backward")
            },
        },
    )


def component_layouts(architecture, family, grad_dtype):
    """BF16ComputeWeight stores one same-coordinate BF16 payload per parameter."""
    if grad_dtype == "bfloat16":
        return ()
    fields = {"experts.gate_up_weight": 3, "experts.down_weight": 3}
    if family != "olmoe":
        fields["router.weight"] = 2
    return tuple(
        ComponentLayout(
            f"blocks.{layer}.moe.{field}",
            ("_data",),
            tuple(range(rank)),
            "mlops/bf16-compute@1",
        )
        for layer in range(architecture.n_layers)
        for field, rank in fields.items()
    )


def _lora_targets(config, family):
    if not config.lora or config.lora["routed_experts"] == "none":
        return ()
    from localmotion_workloads.models.families import family as entry

    targets = config.lora.get("targets")
    return entry(family).lora_targets if targets is None else targets


def _bf16_layouts(config, architecture, family):
    from localmotion_workloads.lora.routed import FACTORS

    native = getattr(config, "native_expert_banks", ())
    layouts = [
        layout
        for layout in component_layouts(architecture, family, config.grad_dtype)
        if layout.parameter not in native
    ]
    if config.grad_dtype == "float32" and config.lora:
        targets = _lora_targets(config, family)
        for index in range(architecture.n_layers):
            module = f"blocks.{index}.moe"
            if any(fnmatchcase(module, target) for target in targets):
                layouts.extend(
                    ComponentLayout(
                        f"{module}.experts.{factor}",
                        ("_data",),
                        (0, 1, 2),
                        "mlops/bf16-compute@1",
                    )
                    for factor in FACTORS
                )
    return tuple(layouts)


def initialization(config, architecture, family, context):
    from localmotion_workloads.initialization.pretrained import describe as base

    exchange = validate_ownership(architecture, context.parallelism)
    if context.temporary is not None:
        return base(family, architecture, context)
    description = base(family, architecture, context)

    # A BF16 compute parameter initializes its FP32 master from the rounded
    # compute value in every layout. Native FP8 uses its checkpoint master.
    copies = {
        f"master.{layout.parameter}": f"{layout.parameter}._data"
        for layout in _bf16_layouts(config, architecture, family)
    }
    if context.weights.kind == "pretrained" or config.lora is not None:
        native = getattr(config, "native_expert_banks", ())

        @contextmanager
        def open_checkpoint(runtime):
            from localmotion_workloads.initialization.expert_parallel import (
                ShardedCheckpoint,
            )

            with description.open(runtime) as loader:
                yield ShardedCheckpoint(
                    loader,
                    rank=exchange.index(context.logical_rank),
                    ranks=exchange.size,
                    native_banks=native,
                    bf16_masters=copies,
                    shared_outer=bool(
                        config.lora and config.lora["routed_experts"] == "shared_outer"
                    ),
                )

        return replace(description, open=open_checkpoint, local_copies=copies)

    @contextmanager
    def open_experts(runtime):
        import torch

        from localmotion_workloads.initialization.expert_parallel import Initialize

        with description.open(runtime) as catalog:
            yield Initialize(
                catalog,
                expert_rank=exchange.index(context.logical_rank),
                ranks=exchange.size,
                std=architecture.initializer_range,
                router_dtype=torch.float32 if family == "olmoe" else torch.bfloat16,
            )

    return replace(description, open=open_experts, local_copies=copies)
