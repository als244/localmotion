"""Use a saved file-backed embedding without importing capture or the model."""

import sys
from pathlib import Path

import torch

from engine_tests.execution._cold import forbid_preparation

forbid_preparation()
from localmotion import Executor, Plan, load_checkpoint, save_checkpoint  # noqa: E402
from localmotion.checkpoint.file_ranges import (  # noqa: E402
    FileRange,
    FileTensorInitializer,
)

root = Path(sys.argv[1])
plan = Plan.load(root / "plan.lm")
path = root / "table"
weights = torch.arange(513 * 9, dtype=torch.float32).reshape(513, 9)
path.write_bytes(b"header" + weights.numpy().tobytes())


def forbid_copy(request, destination):
    raise AssertionError(f"eagerly loading {request.name}")


def ranges(request, length):
    assert request.name == "weight" and request.shape == weights.shape
    assert request.offset == 0 and length == weights.numel()
    return [FileRange(path, 6, weights.nbytes)]


def check(executor, expected):
    ids = torch.tensor([[512, 0, 512, 9, 18], [511, 9, 0, 2, 8]], dtype=torch.int32)
    actual = executor.run(args=((ids,),)).result()
    torch.testing.assert_close(actual.cpu(), expected[ids], rtol=0, atol=0)


with Executor(plan) as executor:
    executor.initialize(FileTensorInitializer(forbid_copy, ranges), chunk_bytes=28)
    assert executor.spill_capacity_bytes < weights.nbytes
    check(executor, weights)
    # An archive must contain all logical rows, including cache misses.
    save_checkpoint(executor, root / "saved.lm", chunk_bytes=512)
    executor.initialize(lambda request, chunk: chunk.zero_(), chunk_bytes=48)
    check(executor, torch.zeros_like(weights))
    load_checkpoint(executor, root / "saved.lm", chunk_bytes=512)
    check(executor, weights)
    save_checkpoint(executor, root / "partial.lm", frozen_state_id="base")
    load_checkpoint(
        executor,
        root / "partial.lm",
        frozen_state_id="base",
        fill_tensor=FileTensorInitializer(forbid_copy, ranges),
    )
    pieces = []
    executor.export_tensors(
        lambda request, chunk: pieces.append(chunk.clone()), chunk_bytes=128
    )
    assert torch.equal(torch.cat(pieces), weights.flatten())
    assert path.read_bytes() == b"header" + weights.numpy().tobytes()

print("Qualified three saved-plan invocations", flush=True)
