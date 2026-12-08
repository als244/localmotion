"""Train for ten FineWeb-Edu updates and trace the final update."""

import argparse
import os

from examples.data.text import DocumentBatches
from localmotion_client import ServiceClient
from localmotion_client.display import CommandTable
from localmotion_client.schedules import WarmupCosine
from localmotion_client.text import text_batch_statistics

from .settings import DATA, OUTPUT


def train(training, batches, steps=10, *, lr_sched=None, report="traces/runtime.html"):
    batches = iter(batches)
    if lr_sched is None:
        lr_sched = WarmupCosine(
            lr=1e-5, min_lr=1e-6, warmup_steps=min(2, steps - 1), total_steps=steps
        )
    table = CommandTable()

    def submit(step):
        batch = next(batches)
        pending_step = training.step(
            batch, optim={"lr": lr_sched(step)}, runtime_trace=step == steps - 1
        )
        return table.track("step", pending_step, batch=text_batch_statistics(batch))

    pending_step = submit(0)
    for step in range(1, steps):
        # Upload and pack the next batch while the current update runs.
        next_step = submit(step)
        pending_step.result()
        pending_step = next_step
    result = pending_step.result()
    result.traces[0].download_report(report).result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", help="Saved plan name from plans.html")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, help="Use a constant learning rate")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        training = service.create_training_client(
            plans=OUTPUT / "plans.lm", plan_name=args.plan
        ).result()
        try:
            data = DocumentBatches(DATA, training=training, force_sequence_length=4096)
            train(
                training,
                data,
                steps=args.steps,
                lr_sched=(lambda step: args.lr) if args.lr is not None else None,
                report=OUTPUT / "runtime.html",
            )
        finally:
            training.close().result()
