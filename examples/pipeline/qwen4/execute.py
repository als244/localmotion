"""Train on consecutive full-length windows and trace the update after timing."""

import argparse
import json
import math
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import monotonic, sleep

from examples.data.text import TokenBatches
from examples.pipeline._qwen_execute import execute_cli, run_updates
from localmotion_client import ServiceClient
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics

from .settings import (
    DATA,
    DECODER,
    EXECUTION,
    LAST_TWO,
    OUTPUT,
    SEQUENCE_LENGTH,
    TOKENS,
)

train = partial(
    run_updates,
    node_count=1,
    sequence_length=SEQUENCE_LENGTH,
    tokens=TOKENS,
    execution=EXECUTION,
)


def save_capture(training):
    deadline = monotonic() + 300
    capture = training.profiler_capture(rank=0).result()
    while capture.record.status == "pending" and monotonic() < deadline:
        sleep(1)
        capture = training.profiler_capture(rank=0).result()
    if capture.record.status != "ready" or capture.report is None:
        raise RuntimeError(f"Profiler {capture.record.status}: {capture.record.error}")
    capture.report.download(OUTPUT / "nsys" / "rank-0.nsys-rep").result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary-steps", type=int, default=50)
    parser.add_argument(
        "--profile", action="store_true", help="Capture two more updates"
    )
    parser.add_argument("--export-weights", type=Path, help="Save the trained weights")
    args = parser.parse_args()
    if args.ordinary_steps < 1:
        parser.error("--ordinary-steps must be positive")
    trace_step = args.ordinary_steps + 1
    steps = trace_step + (2 if args.profile else 0)
    data = TokenBatches(DATA, sequence_length=SEQUENCE_LENGTH, sequences_per_step=1)
    if len(data) < steps:
        parser.error(
            f"The corpus contains {len(data)} complete updates, {steps} needed"
        )
    profiler = {"start_step": trace_step + 1, "num_steps": 2} if args.profile else None
    table = CommandTable(show_supervised=True)
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        training = service.create_training_client(
            plans=OUTPUT / "plans.lm",
            execution=replace(EXECUTION, profiler=profiler),
        ).result()
        try:

            def submit(update):
                batch = data[update - 1]
                return table.track(
                    "step",
                    training.step(
                        batch, optim={"lr": 1e-5}, runtime_trace=update == trace_step
                    ),
                    batch=text_batch_statistics(batch),
                )

            ordinary_seconds = 0.0
            with (OUTPUT / "updates.jsonl").open("x") as records:
                pending = submit(1)
                for update in range(1, steps + 1):
                    # Keep a single packed batch available for SSD lookahead.
                    following = submit(update + 1) if update < steps else None
                    result = pending.result()
                    pending = following
                    if (
                        not math.isfinite(result.loss)
                        or result.completed_updates != update
                    ):
                        raise RuntimeError(
                            f"Invalid training result for update {update}"
                        )
                    seconds = result.execution_seconds
                    record = {"update": update, "loss": result.loss, "seconds": seconds}
                    print(json.dumps(record), file=records, flush=True)
                    if update <= args.ordinary_steps:
                        ordinary_seconds += seconds
                    if update == trace_step:
                        result.traces[0].download_report(
                            OUTPUT / "runtime.html"
                        ).result()
            rate = args.ordinary_steps * SEQUENCE_LENGTH / ordinary_seconds
            print(f"{args.ordinary_steps} ordinary updates: {rate:,.1f} tokens/s")
            if args.export_weights:
                name = "qwen4-last-two" if LAST_TWO else "qwen4-lora"
                weights = training.export_weights(name=name).result()
                weights.download(args.export_weights).result()
        finally:
            training.close().result()
        if args.profile:
            save_capture(training)


if __name__ == "__main__":
    if DECODER:
        execute_cli(train, OUTPUT, __doc__, node_count=1, default_data=DATA)
    else:
        main()
