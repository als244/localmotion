"""Execute a scaled, windowed lookup using only the plan's saved registrations."""

import sys
from pathlib import Path

import torch

from localmotion import Executor, Plan
from localmotion.checkpoint.file_ranges import FileRange, FileTensorInitializer

root = Path(sys.argv[1])
plan = Plan.load(root / "plan.lm")
ids = torch.tensor([[22, 0, 6, 15], [0, 15, 22, 9]])
weights = torch.linspace(-17, 17, 23 * 128).view(23, 128).to(torch.float8_e4m3fn)
path = root / "fp8"
path.write_bytes(weights.view(torch.uint8).numpy().tobytes())


def ranges(chunk, count):
    if chunk.name == "weight":
        assert count == weights.numel()
        return [FileRange(path, 0, weights.nbytes)]


def fill(chunk, data):
    assert chunk.name == "scale"
    data.fill_(0.375)


with Executor(plan) as executor:
    executor.initialize(FileTensorInitializer(fill, ranges))
    for indices in (ids, ids.flip(1)):
        actual = executor.run(args=((indices,),)).result().cpu()
        expected = (weights.float()[indices] * 0.375).bfloat16()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
