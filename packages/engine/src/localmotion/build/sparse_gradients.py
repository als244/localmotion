"""Size compact gradient destinations and verify their producer/consumer contracts."""

from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .optimizer import BuiltOptimizer

import torch
from torch._guards import detect_fake_mode

from localmotion.parallelism.selectors import select, validate_selectors
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.capture.storage import ExplicitMutation
from localmotion.pytorch.optimizer.artifacts import OptimizerTensorRole


def row_capacities(
    model: torch.nn.Module,
    selectors: Mapping[str, int] | None,
    placements: Mapping[str, str],
) -> dict[str, int]:
    if not selectors:
        return {}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    validate_selectors(tuple(parameters), selectors)
    if any(type(n) is not int or n < 1 for n in selectors.values()):
        raise ValueError("sparse_gradient_rows must give a positive row capacity")
    result = {}
    tied: dict[int, list[str]] = {}
    for name, value in parameters.items():
        tied.setdefault(id(value), []).append(name)
    for names in tied.values():
        capacity = select(names, selectors, None)
        if capacity is None:
            continue
        value = parameters[names[0]]
        if value.ndim != 2 or value.shape[0] >= 2**31 or names[0] not in placements:
            raise ValueError(
                "row-sparse gradients require a mapped 2D parameter with int32 row IDs"
            )
        if value.requires_grad:
            result.update(dict.fromkeys(names, capacity))
    return result


def compact_gradient(tensor: torch.Tensor, capacity: int) -> torch.Tensor:
    # Column zero stores an int32 row ID. The final row holds overflow status.
    # Two slots per requested live row keep probing inexpensive at capacity.
    return tensor.new_empty(
        (2 * capacity + 1, tensor.shape[1] + 1), dtype=torch.float32
    )


def resize_gradient_inputs(
    artifact: GraphArtifact, positions: Mapping[int, int], consumers: Collection[str]
) -> GraphArtifact:
    if not positions:
        return artifact
    nodes = [
        node for node in artifact.graph_module.graph.nodes if node.op == "placeholder"
    ]
    examples = list(artifact.example_arguments)
    mode = detect_fake_mode(examples)
    assert mode is not None
    for index, capacity in positions.items():
        tensor = cast(torch.Tensor, examples[index])
        if tensor.ndim != 2 or tensor.dtype != torch.float32:
            raise ValueError("row-sparse gradients require FP32 gradient accumulation")
        for user in nodes[index].users:
            if user.op != "output" and str(user.target) not in consumers:
                raise ValueError(f"no compact-row gradient contract for {user.target}")
        with mode:
            examples[index] = compact_gradient(tensor, capacity)
    mutations = tuple(
        ExplicitMutation(m.input_position, m.replacement_output_leaf, m.argument_name)
        for m in artifact.storage_contract.mutations
        if m.replacement_output_leaf is not None
    )
    from localmotion.pytorch.capture.torch_deprecations import copy_graph_module

    gm = copy_graph_module(artifact.graph_module)
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    FakeTensorProp(gm, mode=mode).propagate_dont_convert_inputs(*examples)
    return GraphArtifact.capture(
        kind=artifact.kind,
        graph_module=gm,
        example_inputs=tuple(examples),
        explicit_mutations=mutations,
        input_provenance=artifact.input_provenance,
    )


def compact_optimizer(
    update: "BuiltOptimizer | None",
    optimizer: torch.optim.Optimizer | None,
    capacities: Mapping[str, int],
) -> "BuiltOptimizer | None":
    if not capacities or update is None:
        return update
    consumers = getattr(optimizer, "row_sparse_gradient_operators", ())
    if not consumers:
        raise ValueError("optimizer does not declare support for row-sparse gradients")
    capture = update.captured
    by_name = {
        b.name: capacities[b.parameter_name]
        for b in capture.bindings
        if b.role is OptimizerTensorRole.GRADIENT
        and b.parameter_name is not None
        and b.parameter_name in capacities
    }
    bindings = tuple(
        replace(b, tensor=compact_gradient(b.tensor, by_name[b.name]))
        if b.name in by_name
        else b
        for b in capture.bindings
    )
    tasks = tuple(
        replace(
            task,
            artifact=resize_gradient_inputs(
                task.artifact,
                {
                    i: by_name[n]
                    for i, n in enumerate(task.binding_names)
                    if n in by_name
                },
                consumers,
            ),
        )
        for task in capture.update_tasks
    )
    return replace(
        update, captured=replace(capture, bindings=bindings, update_tasks=tasks)
    )
