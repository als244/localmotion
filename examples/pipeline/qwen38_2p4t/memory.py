"""Compare both layouts at each GPU budget and verify the saved Plan."""

from localmotion import write_memory_report
from localmotion_client import BatchConfig

from .plan import SEARCH
from .settings import OUTPUT, SPILL_GIB, TOKENS

if __name__ == "__main__":
    write_memory_report(
        OUTPUT / "measurements.lm",
        OUTPUT / "memory.html",
        device_gib=[*range(8, 73, 4), 74, 75, 76, 78, 80],
        spill_gib=SPILL_GIB,
        global_batch=BatchConfig(limits={"token_capacity": TOKENS}),
        search=SEARCH,
        reference_plan=OUTPUT / "plans.lm",
        refine_gib=0.5,
        title="Qwen3.8-2.4T-A95B-FP8 LoRA",
        gpu="H100",
        related_runs=[],
    )
