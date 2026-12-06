"""Fresh worker: saved code must measure without build or runtime initialization."""

import importlib.abc
import sys

import torch
import torch._inductor.compile_fx as compiler
import triton

from localmotion import Measurements, Program


def no_compilation(*args, **kwargs):
    raise AssertionError("measurement tried to compile a finalized task")


class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(
            fullname == name or fullname.startswith(name + ".")
            for name in (
                "localmotion.runtime",
                "localmotion.store",
                "localmotion.pytorch.capture",
                "localmotion.build",
            )
        ):
            raise AssertionError(
                f"measurement imported execution/build module {fullname}"
            )


compiler.compile_fx = compiler.compile_fx_inner = triton.compile = no_compilation
sys.meta_path.insert(0, BlockRuntime())
from localmotion import measure_computation  # noqa: E402

program = Program.load(sys.argv[1])
measurements = measure_computation(program, warmup_seconds=0, measure_seconds=0.001)
measurements.save(sys.argv[2])
assert Measurements.load(sys.argv[2]).tasks.keys() == measurements.tasks.keys()
assert torch.cuda.memory.get_allocator_backend() == "native"
