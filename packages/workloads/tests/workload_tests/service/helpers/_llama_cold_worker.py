"""Run the installed worker with compilation/capture/planning forbidden."""

import sys
from pathlib import Path

import triton
from triton.runtime.autotuner import Autotuner

repository = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "packages/engine/tests").is_dir()
)
sys.path.insert(0, str(repository / "packages/engine/tests"))
from engine_tests.execution._cold import forbid_preparation, forbidden  # noqa: E402

forbid_preparation("localmotion_workloads.models.families.llama3.implementations")
Autotuner._bench = forbidden
compiled = set()


def listener(**event):
    if not event["cache_hit"]:
        source = event["src"]
        kernel = f"{source.fn.module}.{source.name}"
        assert kernel in {
            "mlops.kernels.rms_norm.fwd_rms_norm",
            "mlops.kernels.short_rms_norm.fwd_rms_norm_head",
            "mlops.kernels.rms_norm.bwd_rms_norm",
            "mlops.kernels.short_rms_norm.bwd_rms_norm_head",
            "mlops.kernels.swiglu._forward_kernel",
            "mlops.kernels.swiglu._backward_kernel",
            "mlops.kernels.rope._rope_table_kernel",
            "mlops.kernels.embedding._segment_kernel",
            "mlops.kernels.adamw.fused_adamw",
            "mlops.kernels.objectives.head._kernel",
        }, kernel
        compiled.add(kernel)


triton.knobs.compilation.listener = listener
from localmotion.training.worker.bootstrap import main  # noqa: E402

main()
# Fixed provider kernels can initialize on a cold worker, as in the previous
# Llama execution qualification. No graph/task compilation or autotuning occurs.
print(
    "Qualified cold Llama worker; fixed provider kernels:", sorted(compiled), flush=True
)
