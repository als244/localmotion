"""Build local experts, caller-provided experts, or experts sharing a live EP buffer."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn


@contextmanager
def _parameter_defaults(device, dtype):
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype or previous_dtype)
        with torch.device(device or torch.get_default_device()):
            yield
    finally:
        torch.set_default_dtype(previous_dtype)


def _make_layer(layer_type, options, group, buffer, device, parameter_device, cleanup):
    layer = layer_type(options, group, buffer=buffer, device=device)
    cleanup.callback(layer.close)
    if parameter_device != device:
        # Copy logical parameters out of the communication bank before publication.
        for name, parameter in tuple(layer.named_parameters()):
            value = parameter.detach().to(parameter_device, copy=True).contiguous()
            layer.register_parameter(
                name, nn.Parameter(value, requires_grad=parameter.requires_grad)
            )
    return layer


def _provider(
    config,
    ranks,
    backend,
    renormalize_topk,
    router_dtype,
    weight_grad_dtype,
    compute_precision,
    activation_transport,
):
    import mlops.expert_parallel as ep

    geometry = dict(
        ep_size=ranks,
        num_experts=config.n_experts,
        top_k=config.top_k,
        model_dim=config.d_model,
        expert_hidden_dim=config.d_ff_expert,
        renormalize_topk=renormalize_topk,
        share_expert_banks=True,
        init_std=getattr(config, "initializer_range", 0.02),
        router_dtype=router_dtype or torch.bfloat16,
        router_weight_grad_dtype=torch.float32
        if router_dtype == torch.float32
        else weight_grad_dtype,
        weight_grad_dtype=weight_grad_dtype,
        compute_precision=compute_precision,
    )
    if backend == "te":
        return ep.TEMoE, ep.TEMoEConfig(**geometry)
    return ep.QuackMoE, ep.QuackMoEConfig(
        **geometry, activation_transport=activation_transport
    )


def _live_devices(device, parameter_device):
    device = torch.device(device or "cuda")
    if device.type != "cuda":
        raise ValueError("expert parallelism requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    parameter_device = torch.device(parameter_device or device)
    if parameter_device != device and parameter_device.type != "cpu":
        raise ValueError("Parameters must start on the compute device or CPU")
    return device, parameter_device


@contextmanager
def expert_construction(
    config,
    *,
    renormalize_topk,
    ep_group=None,
    token_capacity=None,
    buffer=None,
    device=None,
    parameter_device=None,
    dtype=None,
    router_dtype=None,
    compute_precision="bf16",
    weight_grad_dtype=torch.bfloat16,
    activation_transport="bf16",
    expert_backend="quack",
    expert_factory=None,
):
    """Yield the layer factory while constructing the model's parameters.

    Local and single-rank models use their ordinary expert layers. A supplied
    factory binds layers to external resources, including resources in saved
    Programs. Live multi-rank EP shares one buffer across all constructed layers.
    """
    if expert_backend not in {"quack", "te"}:
        raise ValueError("expert_backend must be quack or te")
    if expert_backend == "te" and activation_transport != "bf16":
        raise ValueError("TEMoE requires BF16 activation transport")
    if expert_factory is not None:
        if any(value is not None for value in (ep_group, token_capacity, buffer)):
            raise ValueError("expert_factory cannot be combined with live EP resources")
        with _parameter_defaults(parameter_device or device, dtype):
            yield expert_factory
        return

    if ep_group is None and (buffer is not None or token_capacity is not None):
        raise ValueError("a communication buffer requires an EP process group")
    ranks = torch.distributed.get_world_size(ep_group) if ep_group is not None else 1
    if ranks == 1:
        with _parameter_defaults(parameter_device or device, dtype):
            yield lambda: None
        return

    if config.n_layers < 1:
        raise ValueError("an EP model must contain at least one layer")
    if (token_capacity is None) == (buffer is None):
        raise ValueError("EP requires exactly one of token_capacity or buffer")
    if token_capacity is not None and (
        type(token_capacity) is not int or token_capacity <= 0
    ):
        raise ValueError("token_capacity must be a positive integer")
    if dtype is not None and dtype != torch.bfloat16:
        raise ValueError("EP hidden activation dtype must be BF16")

    device, parameter_device = _live_devices(device, parameter_device)
    layer_type, options = _provider(
        config,
        ranks,
        expert_backend,
        renormalize_topk,
        router_dtype,
        weight_grad_dtype,
        compute_precision,
        activation_transport,
    )
    with torch.cuda.device(device), ExitStack() as cleanup:
        if buffer is None:
            from mlops.expert_parallel import create_buffer

            buffer = create_buffer(options, token_capacity, ep_group)
            cleanup.callback(buffer.destroy)
        make_layer = partial(
            _make_layer,
            layer_type,
            options,
            ep_group,
            buffer,
            device,
            parameter_device,
            cleanup,
        )
        with _parameter_defaults(parameter_device, torch.bfloat16):
            yield make_layer
        # Successful construction transfers the layers and any owned buffer to Model.close().
        cleanup.pop_all()


def close_experts(layers, *, destroy_buffer):
    """Close layer runtimes first, then the model-owned communication buffer."""
    layers = [layer for layer in layers if layer is not None]
    with ExitStack() as cleanup:
        if destroy_buffer and layers:
            cleanup.callback(layers[0].communication_buffer.destroy)
        for layer in layers:
            cleanup.callback(layer.close)
