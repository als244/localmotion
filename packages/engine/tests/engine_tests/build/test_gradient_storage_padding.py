"""Optimizer communication padding belongs to its own buffer, not the producer."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from localmotion import Parallelism
from localmotion.build.gradient_ops import (
    GradientOperations,
    _padding,
    capture_gradient_operations,
)
from localmotion.build.lowering.objects import ObjectCatalog
from localmotion.build.lowering.training.gradients import gradient_templates
from localmotion.build.lowering.training.records import GradientBinding, TrainingObjects
from localmotion.build.parallelism import model_parallelism
from localmotion.build.training_capture import capture_training_model
from localmotion.ir import ObjectRole, Persistence
from localmotion.parallelism.reductions import gradient_reduction
from localmotion.pytorch.operators.materialize import PAD_STORAGE
from localmotion.pytorch.representations import is_wrapper


def test_reduced_gradient_uses_plain_fp32_storage_for_a_bf16_compute_weight():
    from mlops.expert_parallel.parameters import BF16ComputeWeight

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(
        BF16ComputeWeight(torch.empty(2, 4, dtype=torch.bfloat16, device="meta"))
    )
    _, ownership = model_parallelism(
        model,
        Parallelism.dp(
            ranks_per_replica=2,
            compute_weights="replicated",
            gradients="replicated",
            optimizer="replicated",
        ),
    )
    training = capture_training_model(
        model,
        lambda mod, x: (mod.weight.to(x.dtype) * x).float().sum(),
        (torch.empty(2, 4, dtype=torch.bfloat16),),
        {},
        num_examples=1,
        example_calls=None,
        fuse_narrow_gradient_accumulation=False,
        partition="whole",
        graph_pair_policy=None,
        gradient_dtype=torch.float32,
        device_index=0,
    )
    padding = capture_gradient_operations(
        model,
        training,
        ownership,
        torch.float32,
        destination="optimizer",
    )["weight"].padding
    assert padding is not None
    (sample,) = padding.example_arguments
    assert sample.dtype == torch.float32 and not is_wrapper(sample)
    gradient = torch.linspace(0.001, 0.008, 8).reshape(2, 4)
    (result,) = padding.graph_module(gradient)
    torch.testing.assert_close(result, gradient.flatten(), atol=0, rtol=0)
    assert result.data_ptr() != gradient.data_ptr()


@pytest.mark.parametrize(
    "gradients,optimizer",
    [("replicated", "replicated"), ("replicated", "sharded"), ("sharded", "sharded")],
)
def test_replicated_gradient_keeps_its_extent_before_optimizer_padding(
    gradients, optimizer
):
    with FakeTensorMode():
        model = torch.nn.Linear(11, 7, bias=False, device="cuda")
        _, (ownership,) = model_parallelism(
            model,
            Parallelism.dp(
                ranks_per_replica=2,
                compute_weights="replicated",
                gradients=gradients,
                optimizer=optimizer,
                min_shard_bytes=0,
            ),
        )
        reduce = gradient_reduction(ownership, destination="optimizer")
        spill = gradient_reduction(ownership, destination="gradients")
        gradient = torch.empty(7, 11, dtype=torch.float32, device="cuda")
        if gradients == "sharded":
            gradient = PAD_STORAGE(gradient, 78)
        catalog = ObjectCatalog(device_id="device0")
        weight_id = catalog.add(
            model.weight, role=ObjectRole.PARAMETER, persistence=Persistence.RUN
        )
        source = catalog.add(
            gradient, role=ObjectRole.GRADIENT, persistence=Persistence.STEP
        )
        physical_bytes = gradient.untyped_storage().nbytes()
        objects = TrainingObjects(
            catalog,
            (),
            (),
            {"weight": weight_id},
            (GradientBinding("weight", weight_id, source),),
            {weight_id: source},
            (),
        )
        padding = _padding(
            gradient,
            reduce.padded_elements,
            copy=reduce.phases[0].operation == "all_reduce",
        )
        operation = GradientOperations(
            reduce, spill, torch.empty(reduce.result_elements, device="cuda"), padding
        )
        # This unit checks lowering's ownership contract, independent of compiling
        # the padding task. The distributed saved-Plan test executes every phase.
        compiled = SimpleNamespace(
            definitions={}, inputs={}, key=lambda *_args: "padding"
        )
        (template,), _ = gradient_templates(
            {"weight": operation}, objects, compiled, for_optimizer=True
        )
    assert catalog.alias_size(catalog.alias_id(source)) == physical_bytes
    if template["padding"] is not None:
        padded = template["padding"]["output"]
        assert padded != source
        assert (
            catalog.alias_size(catalog.alias_id(padded)) == reduce.padded_elements * 4
        )
        reference = torch.arange(77, dtype=torch.float32).reshape(7, 11)
        (value,) = padding.graph_module(reference)
        torch.testing.assert_close(value[:77], reference.flatten())
        assert value.numel() == reduce.padded_elements
        assert torch.count_nonzero(value[77:]) == 0
