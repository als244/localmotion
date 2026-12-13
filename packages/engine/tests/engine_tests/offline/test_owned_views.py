"""The shared plan resolves tensor views by logical group order, not worker ID."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from localmotion import Parallelism, Program
from localmotion.communication.binding.ranks import RankAssignment
from localmotion.communication.requests import weight_gather_dtype
from localmotion.execution.storage import Storage
from localmotion.ir import AliasGroupSpec, DeviceSpec, ObjectSpec
from localmotion.parallelism.views import owned_view_offsets


def program():
    return Program(
        devices=(DeviceSpec("device"),),
        alias_groups=(AliasGroupSpec("weight", "device", 72),),
        objects=(
            ObjectSpec("model_weight", "weight", 0, 70),
            ObjectSpec("owned", "weight", 0, 36),
        ),
        tasks=(),
        task_definitions=(),
        parallelism=Parallelism.dp(
            ranks_per_replica=2, num_replicas=2, min_shard_bytes=0
        ),
        bindings={
            "owned_parameter_views": {
                "owned": {
                    "groups": ((1, 0), (3, 2)),
                    "elements": 18,
                    "dtype": "torch.bfloat16",
                    "parameter_name": "weight",
                }
            }
        },
    )


def test_owned_views_follow_logical_group_order_after_worker_reassignment(tmp_path):
    source = program()
    source.save(tmp_path / "program.lm")
    source = Program.load(tmp_path / "program.lm")
    assignment = RankAssignment.resolve(4, {0: 2, 1: 1, 2: 0, 3: 3})
    offsets = [
        owned_view_offsets(source, logical)["owned"]
        for logical in assignment.logical_by_worker
    ]
    assert offsets == [18, 0, 18, 0]
    assert source.objects[1].offset_bytes == 0  # Shared artifact was not mutated.


def test_encoded_gather_uses_the_same_byte_range_as_its_optimizer_view():
    source = program()
    buffer = torch.arange(72, dtype=torch.uint8)
    storage = SimpleNamespace(
        device="cpu",
        aliases={"owned": "weight"},
        file_caches={},
        owner=lambda _: buffer,
        owned_byte_offsets=owned_view_offsets(source, 0, in_bytes=True),
    )
    physical = {
        "device_type": "cuda",
        "dtype": "torch.uint16",
        "shape": (18,),
        "stride": (1,),
    }
    transport = {
        **physical,
        "dtype": weight_gather_dtype(physical["dtype"]),
        "shape": (36,),
    }
    optimizer_view = Storage.argument(storage, "owned", physical)
    gather_view = Storage.argument(storage, "owned", transport)
    assert optimizer_view.data_ptr() == gather_view.data_ptr() == buffer[36:].data_ptr()
    assert torch.equal(optimizer_view.view(torch.uint8), gather_view)


@pytest.mark.parametrize("rank", [-1, 4, True])
def test_invalid_logical_rank_is_rejected(rank):
    with pytest.raises(ValueError, match="outside"):
        owned_view_offsets(program(), rank)


def test_owned_view_requires_matching_full_buffer_capacity():
    source = program()
    source = replace(source, alias_groups=(AliasGroupSpec("weight", "device", 80),))
    with pytest.raises(ValueError, match="full-buffer geometry"):
        owned_view_offsets(source, 0)
