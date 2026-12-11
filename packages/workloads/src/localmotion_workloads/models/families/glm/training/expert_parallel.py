"""GLM geometry bound to the shared Quack LoRA resource and generic ownership."""

from dataclasses import asdict

from localmotion import Resource
from localmotion.training.components import ModelBuild
from localmotion_workloads.components.expert_parallel import (
    runtime_name,
    sharded_factors,
    validate_parameters,
)
from localmotion_workloads.integrations import EXPERT_RESOURCE_FACTORY

from .components import adapter_layout, layers, layouts


def validate(config):
    if config.lora is None:
        raise ValueError("GLM expert parallelism requires LoRA")
    if adapter_layout(config) != "none" and (
        config.lora_dtype != "bfloat16" or config.lora["rank"] % 16
    ):
        raise ValueError("EP LoRA requires BF16 factors and rank divisible by 16")
    if config.architecture["expert_storage"] not in ("bf16", "fp8_block"):
        raise ValueError("EP LoRA supports BF16 or native block-FP8 expert storage")


def ownership(config, parallelism):
    names = []
    layout = adapter_layout(config)
    for layer in layers(config.architecture):
        prefix = f"layers.{layer}.mlp"
        names.extend(
            f"{prefix}.experts.{name}" for name in ("gate_up_weight", "down_weight")
        )
        names.extend(sharded_factors(parallelism, prefix, layout))
    return validate_parameters(parallelism, names)


def describe(config, parallelism, tokens):
    validate(config)
    exchange = ownership(config, parallelism)
    c = config.catalog.Config(**config.architecture)
    ranks = exchange.size
    if not 2 <= ranks <= 128 or c.num_local_experts % ranks:
        raise ValueError("expert count must divide evenly over 2..128 ranks")
    if c.hidden_size % 128 or c.moe_intermediate_size % 128:
        raise ValueError("expert feature/hidden widths must be multiples of 128")
    name = runtime_name(tokens)
    return name, Resource(
        EXPERT_RESOURCE_FACTORY,
        {
            "config": {
                "ep_size": ranks,
                "num_experts": c.num_local_experts,
                "top_k": c.num_experts_per_tok,
                "model_dim": c.hidden_size,
                "expert_hidden_dim": c.moe_intermediate_size,
                "tokens_per_rank": tokens,
                "router_dtype": "bfloat16",
                "router_weight_grad_dtype": "bfloat16",
                "weight_grad_dtype": config.grad_dtype,
                "compute_precision": c.expert_storage,
                "share_expert_banks": True,
                "init_std": c.initializer_range,
                "swiglu_limit": c.swiglu_limit,
                "gemm_tuned": False,
            },
            "lora": {
                "rank": config.lora["rank"],
                "routed_experts": adapter_layout(config),
                "alpha": config.lora["alpha"],
                "gradient_dtype": config.grad_dtype,
            },
            "runtime": name,
        },
        {"exchange": exchange},
    )


def build(config, context):
    from localmotion_client._records import plain

    from .allocations import contracts, preparations

    (tokens,) = context.layout.local_shape(("inputs", "tokens"))
    name, resource = describe(config, context.parallelism, tokens)
    return ModelBuild(
        {**asdict(config), "expert_options": plain(resource.options)},
        resources={name: resource},
        grad_dtype=config.grad_dtype,
        operator_preparation=preparations(config),
        allocation_invariants=contracts(config),
        component_layouts=layouts(config),
    )
