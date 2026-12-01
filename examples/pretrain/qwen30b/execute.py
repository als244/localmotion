"""Train for ten FineWeb-Edu updates and trace the final update."""

from examples.training.text_data import DocumentBatches
from localmotion_client.display import CommandTable
from localmotion_client.schedules import WarmupCosine
from localmotion_client.text import text_batch_statistics

from .service import local_client


def train(training, batches, steps=10):
    batches = iter(batches)
    lr = WarmupCosine(lr=1e-5, min_lr=1e-6, warmup_steps=2, total_steps=steps)
    table = CommandTable()
    batch = next(batches)
    for step in range(steps):
        pending = training.step(
            batch, optim={"lr": lr(step)}, runtime_trace=step == steps - 1
        )
        table.track("step", pending, batch=text_batch_statistics(batch))
        if step + 1 < steps:
            batch = next(batches)
        result = pending.result()
    result.traces[0].download_report("traces/runtime.html").result()


if __name__ == "__main__":
    with local_client() as service:
        saved = service.artifacts.upload("plans.lm").result()
        training = service.create_training_client(plans=saved).result()
        try:
            data = DocumentBatches("data/fineweb-qwen3", training=training)
            train(training, data)
        finally:
            training.close().result()
