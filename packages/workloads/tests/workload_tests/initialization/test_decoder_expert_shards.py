"""Verify checkpoint and adapter subranges for both expert storage layouts."""

import math
import os
from dataclasses import replace

import pytest
import torch

from localmotion.artifacts.tensors import TensorChunk
from localmotion.checkpoint.file_ranges import FileRange
from localmotion_workloads.initialization.expert_parallel import ShardedCheckpoint


class Values:
    def __init__(self, name, tensor):
        self.name, self.tensor = name, tensor

    def __call__(self, request, destination):
        assert request.name == self.name
        assert tuple(request.shape) == tuple(self.tensor.shape)
        destination.copy_(
            self.tensor.flatten()[request.offset : request.offset + destination.numel()]
        )

    def checkpoint_ranges(self, request, elements):
        return (request.name, tuple(request.shape), request.offset, elements)


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires preadv")
def test_rank_owned_gate_up_reads_complete_pairs_into_their_final_rows(tmp_path):
    name = "blocks.0.moe.experts.gate_up_weight"
    full = torch.arange(4 * 14 * 5, dtype=torch.int16).reshape(4, 14, 5)
    path = tmp_path / "experts"
    path.write_bytes(full.numpy().tobytes())
    scalar_reads = []

    class FileValues(Values):
        def checkpoint_ranges(self, request, elements):
            width = request.dtype.itemsize
            return [FileRange(path, request.offset * width, elements * width)]

        def __call__(self, request, destination):
            scalar_reads.append(destination.numel())
            super().__call__(request, destination)

    read = ShardedCheckpoint(FileValues(name, full), rank=1, ranks=2)
    expected = full[2:].view(2, 2, 7, 5).transpose(1, 2).reshape(-1)
    request = TensorChunk(name, (2, 14, 5), full.dtype, 0, expected.numel())
    for first, end in ((0, len(expected)), (7, 124), (69, 72), (134, 140)):
        scalar_reads.clear()
        output = torch.empty(end - first, dtype=full.dtype)
        read(replace(request, offset=first), output)
        assert torch.equal(output, expected[first:end])
        if first == 0:
            assert not scalar_reads
        else:
            assert all(n <= 5 for n in scalar_reads)


@pytest.mark.parametrize(
    "name,raw,paired",
    [
        ("gate_up_weight._data", False, True),
        ("gate_up_weight._data", True, False),
        ("gate_up_weight._scale", True, False),
        ("lora_gate_up_b._data", False, True),
        ("lora_gate_up_a", False, False),
        ("down_weight._data", False, False),
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_rank_owned_checkpoint_subranges(name, raw, paired, rank):
    root = "blocks.2.moe.experts."
    logical = root + name.split(".")[0]
    source_name = root + name if raw else logical
    full = torch.arange(4 * 270 * 3).reshape(4, 270, 3)
    local = full.chunk(2)[rank]
    expected = (
        local.reshape(2, 2, 135, 3).transpose(1, 2).reshape_as(local)
        if paired
        else local
    )
    read = ShardedCheckpoint(
        Values(source_name, full),
        rank=rank,
        ranks=2,
        native_banks=(logical,) if raw else (),
    )
    request = TensorChunk(root + name, tuple(local.shape), full.dtype, 0, local.numel())
    for first, stop in (
        (0, 1),
        (8, 14),
        (759, 821),
        (23, local.numel() - 3),
        (local.numel(), local.numel()),
    ):
        chunk = replace(request, offset=first)
        dest = torch.empty(stop - first, dtype=full.dtype)
        read(chunk, dest)
        torch.testing.assert_close(dest, expected.flatten()[first:stop], rtol=0, atol=0)
        direct = read.checkpoint_ranges(chunk, stop - first)
        if paired:
            assert direct is None
        else:
            assert direct == (
                source_name,
                tuple(full.shape),
                rank * math.prod(local.shape) + first,
                stop - first,
            )


@pytest.mark.parametrize("bank", ["gate_up_weight", "down_weight"])
def test_promoted_fp8_master_starts_at_bf16_compute_value(bank):
    logical = "blocks.1.moe.experts." + bank
    master = "master." + logical
    full = torch.linspace(-0.79, 0.83, 4 * 272 * 149).reshape(4, 272, 149)
    read = ShardedCheckpoint(
        Values(logical, full), rank=1, ranks=2, bf16_masters=(master,)
    )
    local = full.chunk(2)[1]
    if bank == "gate_up_weight":
        local = local.reshape(2, 2, 136, 149).transpose(1, 2).reshape_as(local)
    expected = local.flatten()[31:-17]
    request = TensorChunk(master, tuple(local.shape), torch.float32, 31, local.numel())
    actual = torch.empty_like(expected)
    assert read.checkpoint_ranges(request, actual.numel()) is None
    read(request, actual)
    torch.testing.assert_close(actual, expected.bfloat16().float(), rtol=0, atol=0)
    assert not torch.equal(actual, expected)
