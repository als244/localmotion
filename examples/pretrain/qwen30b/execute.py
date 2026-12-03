"""Train for ten FineWeb-Edu updates and trace the final update."""

from examples.data.text import DocumentBatches
from localmotion_client.display import CommandTable
from localmotion_client.schedules import WarmupCosine
from localmotion_client.text import text_batch_statistics

from .service import local_client


def train(training, batches, steps=10):
    batches = iter(batches)
    lr_sched = WarmupCosine(lr=1e-5, min_lr=1e-6, warmup_steps=2, total_steps=steps)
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
    result.traces[0].download_report("traces/runtime.html").result()


if __name__ == "__main__":
    with local_client() as service:
        training = service.create_training_client(plans="plans.lm").result()
        try:
            data = DocumentBatches(
                "data/fineweb-qwen3", training=training, force_sequence_length=4096
            )
            train(training, data)
        finally:
            training.close().result()
