"""Bind independent expert modules to the runtime for their exchange geometry."""

from itertools import repeat

import torch


def configuration(settings):
    """Materialize the provider's configuration only in a model/resource worker."""
    from mlops.expert_parallel import QuackMoEConfig

    values = dict(settings)
    for name in ("router_dtype", "router_weight_grad_dtype", "weight_grad_dtype"):
        values[name] = {"float32": torch.float32, "bfloat16": torch.bfloat16}[
            values[name]
        ]
    return QuackMoEConfig(**values)


def initialize(*, name, device, groups, options):
    """Translate portable workload options into the existing provider factory.

    The provider owns allocation, registration and cleanup, including failures.
    This adapter never opens an additional group or owns a second buffer.
    """
    from mlops.expert_parallel.quack.config import config_signature
    from mlops.expert_parallel.quack.resources import initialize as initialize_provider

    def signature(options):
        base = config_signature(configuration(options["config"]))
        if "lora" in options:
            from mlops.expert_parallel.lora import signature as lora_signature

            return lora_signature(base, lora_configuration(options["lora"]))
        return base

    if "runtimes" in options:
        layers = [
            {"name": key, "config": signature(spec)}
            for key, spec in options["runtimes"].items()
        ]
    else:
        names = (options["runtime"],) if "runtime" in options else options["layers"]
        spec = signature(options)
        layers = [{"name": layer, "config": spec} for layer in names]
    return initialize_provider(
        name=name, device=device, groups=groups, options={"layers": layers}
    )


def layer_names(options):
    """Each call supplies its weights and saved activations to this runtime.

    Older Programs address separately registered per-layer runtimes.
    """
    if "runtime" in options:
        return repeat(options["runtime"])
    return iter(options["layers"])


def lora_configuration(values):
    from mlops.expert_parallel.lora import LoRAConfig

    return LoRAConfig(
        rank=values["rank"],
        routed_experts=values.get("routed_experts", "per_expert"),
        alpha=values["alpha"],
        gradient_dtype=getattr(torch, values["gradient_dtype"]),
    )


def lora_factory(options):
    """Deferred expert-only provider; routing and shared experts stay in the model."""
    from mlops.expert_parallel import QuackMoELoRA

    names = layer_names(options)
    config = configuration(options["config"])
    lora = lora_configuration(options["lora"])

    def create(selected):
        if selected is None:
            if lora.routed_experts != "none":
                raise ValueError(
                    "EP LoRA targets must include every routed expert module"
                )
        elif (
            selected.rank,
            selected.alpha,
            selected.factor_dtype,
            selected.routed_experts,
        ) != (
            lora.rank,
            lora.alpha,
            lora.compute_dtype,
            lora.routed_experts,
        ):
            raise ValueError("routed adapter differs from its prepared resource")
        result = QuackMoELoRA.from_resource(config, next(names), lora=lora)
        result.register_parameter("router_weight", None)
        return result

    return create


def model(entry, config, options, precision):
    from localmotion_workloads.components.expert_parallel import runtime_name

    precision.apply()
    return construct(
        entry.model_class("mlops"),
        config,
        options,
        repeat(runtime_name(options.tokens_per_rank)),
    )


def construct(model_class, config, options, layer_names):
    """Construct meta tensors; named resources are opened by the existing engine."""
    from mlops.expert_parallel import QuackMoE

    names = iter(layer_names)
    return model_class(
        config,
        parameter_device="meta",
        dtype=torch.bfloat16,
        expert_factory=lambda: QuackMoE.from_resource(options, next(names)),
    )


def bind_decoder(model, options):
    """Bind each decoder MoE to the runtime for its weight storage."""
    from mlops.expert_parallel import QuackMoE, QuackMoELoRA

    from localmotion_workloads.models.experts import take_router

    for module_name, name in options["bindings"].items():
        module = model.get_submodule(module_name)
        spec = options["runtimes"][name]
        config = configuration(spec["config"])
        if "lora" in spec:
            experts = QuackMoELoRA.from_resource(
                config, name, lora=lora_configuration(spec["lora"])
            )
        else:
            experts = QuackMoE.from_resource(config, name)
        router = take_router(experts)
        router.weight.requires_grad_(module.router.weight.requires_grad)
        logical = dict(module.experts.named_parameters())
        for key, parameter in experts.named_parameters():
            parameter.requires_grad_(logical[key].requires_grad)
        module.router, module.experts = router, experts
        module.expert_parallel = True
    return model
