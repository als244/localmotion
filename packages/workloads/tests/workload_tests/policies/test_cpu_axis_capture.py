"""Check CPU-only capture independently of the test runner's CUDA context."""

import os
import subprocess
import sys
from itertools import product


def test_chunk_capture_without_visible_gpus():
    # AOTAutograd saves the CUDA RNG when a GPU is visible, even for CPU
    # inputs. Set visibility before importing torch in a fresh interpreter.
    result = subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    import torch

    from workload_tests.policies.test_fp8_axis_chunking import mhc_capture, mhc_inputs
    from workload_tests.policies.test_sonic_axis_chunking import captured, inputs_for

    assert not torch.cuda.is_available()
    assert not torch.cuda.is_initialized()
    for batch, mode, shared in product(
        (1, 2), ("topk_then_softmax", "sigmoid_noaux_tc"), (False, True)
    ):
        captured(inputs_for(batch, "random", shared_outer=shared), mode, batch)
        assert not torch.cuda.is_initialized()
    mhc_capture(mhc_inputs(), 64)
    assert not torch.cuda.is_initialized()
