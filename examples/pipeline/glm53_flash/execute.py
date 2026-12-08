"""Fine-tune the adapters and save the runtime report and trained weights."""

import os

from localmotion_client import ServiceClient
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics

from .corpus import batches
from .settings import OUTPUT, STEPS


def main():
    data = iter(batches())
    table = CommandTable(show_supervised=True)
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        training = service.create_training_client(plans=OUTPUT / "plans.lm").result()
        try:

            def submit(update):
                batch = next(data)
                step = training.step(
                    batch, optim={"lr": 1e-5}, runtime_trace=update == 2
                )
                return table.track("step", step, batch=text_batch_statistics(batch))

            pending_step = submit(1)
            for update in range(1, STEPS + 1):
                next_step = submit(update + 1) if update < STEPS else None
                result = pending_step.result()
                if update == 2:
                    result.traces[0].download_report(OUTPUT / "runtime.html").result()
                pending_step = next_step

            training.export_weights(name="glm53-lora").result().download(
                OUTPUT / "lora-weights"
            ).result()
        finally:
            training.close().result()


if __name__ == "__main__":
    main()
