"""Plan a complete Qwen4 update within the requested memory budgets."""

import argparse
from pathlib import Path

from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

from .settings import DEVICE_GIB, OUTPUT, SEQUENCE_LENGTH, SPILL_GIB, TOKENS, VARIANT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-gib", type=float, default=DEVICE_GIB, help="GPU memory budget in GiB"
    )
    parser.add_argument(
        "--spill-gib", type=float, default=SPILL_GIB, help="Host spill budget in GiB"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Plan directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan_training(
        OUTPUT / "measurements.lm",
        args.output / "plans.lm",
        global_batch=BatchConfig(
            limits={
                "token_capacity": TOKENS,
                "max_sequence_length": SEQUENCE_LENGTH,
                "max_sequences": TOKENS // SEQUENCE_LENGTH,
            }
        ),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=args.device_gib, spill_gib=args.spill_gib)]
        ),
        report=args.output / "plans.html",
        report_alternatives=["data_ordering"] if VARIANT == "decoder-128k" else [],
        # Match the sweep's deterministic search order for the 8K layout comparison.
        workers=1 if VARIANT == "decoder-8k" else 8,
    )
