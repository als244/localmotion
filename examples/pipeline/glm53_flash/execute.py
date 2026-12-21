"""Fine-tune the adapters and save the runtime report and trained weights."""

import argparse
import os
from time import monotonic, sleep

from examples.pipeline._profiling import parse_profile_args
from localmotion_client import Execution, ServiceClient
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics

from .corpus import batches
from .settings import OUTPUT, PROFILER_STEPS, RANKS, STEPS, TRACE_STEP


def wait_for_start(training, step):
    # Once this update runs, the previous one has released its input slot.
    step.accepted().result()
    while True:
        state = training.requests.status(step.request_id).result().state
        if state == "running":
            return
        if state != "accepted":
            step.result()
            return
        sleep(0.02)


def save_captures(training, ranks):
    # Workers finalize profiler reports when the run closes.
    deadline = monotonic() + 300
    for rank in ranks:
        capture = training.profiler_capture(rank=rank).result()
        while capture.record.status == "pending" and monotonic() < deadline:
            sleep(1)
            capture = training.profiler_capture(rank=rank).result()
        if capture.record.status != "ready" or capture.report is None:
            raise RuntimeError(
                f"Rank {rank} capture: {capture.record.status} ({capture.record.error})"
            )
        capture.report.download(OUTPUT / "nsys" / f"rank-{rank}.nsys-rep").result()


def main():
    args = parse_profile_args(argparse.ArgumentParser(description=__doc__))
    # This example runs on one eight-worker node.
    ranks = (
        list(range(RANKS)) if args.profile_ranks == "all" else args.profile_ranks or [0]
    )
    data = iter(batches())
    table = CommandTable(show_supervised=True)
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        training = service.create_training_client(
            plans=OUTPUT / "plans.lm",
            checkpoint_path=os.environ.get("GLM_CHECKPOINT"),
            execution=Execution(
                profiler={
                    "start_step": TRACE_STEP + 1,
                    "num_steps": PROFILER_STEPS,
                    "ranks": ranks,
                }
            ),
        ).result()
        try:

            def submit(update):
                batch = next(data)
                step = training.step(
                    batch, optim={"lr": 1e-5}, runtime_trace=update == TRACE_STEP
                )
                return table.track("step", step, batch=text_batch_statistics(batch))

            pending_step = submit(1)
            for update in range(1, STEPS + 1):
                next_step = None
                if update < STEPS:
                    wait_for_start(training, pending_step)
                    next_step = submit(update + 1)
                result = pending_step.result()
                if update == TRACE_STEP:
                    trace = result.traces[0]
                pending_step = next_step

            weights = training.export_weights(name="glm53-lora").result()
        finally:
            training.close().result()
        trace.download_report(OUTPUT / "runtime.html").result()
        weights.download(OUTPUT / "lora-weights").result()
        save_captures(training, ranks)


if __name__ == "__main__":
    main()
