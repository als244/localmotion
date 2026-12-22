"""Full-parameter Qwen3.5-9B fine-tuning on UltraChat.

Run with python -m examples.client.qwen35_9b_full.
Use --steps 2 and set --device-gib to 12, 24 or 75 for the single-H100 benchmarks.
"""

import json
from itertools import repeat

from examples.data.text import ConversationBatches
from localmotion_client import (
    SSH,
    BatchConfig,
    Memory,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
)
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics

from ._options import arguments


def train(name, *, device_gib):
    options = arguments(name, "ultrachat-qwen35", device_gib=device_gib)
    service = (
        ServiceClient(options.url)
        if options.url
        else ServiceClient(ssh=SSH(options.host, options.port))
    )
    with service:
        creation = service.create_training_client(
            model=Model.from_pretrained("Qwen/Qwen3.5-9B"),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer(
                "adamw",
                precision={
                    "gradient_dtype": "bfloat16",
                    "opt_state_dtype": "bfloat16",
                    "master_dtype": "bfloat16",
                    "parameter_rounding": "stochastic",
                    "opt_state_rounding": "stochastic",
                },
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 65536,
                    "max_sequence_length": 8192,
                    "max_sequences": 64,
                }
            ),
            memory=Memory(device_gib=options.device_gib, spill_gib=128),
            progress=True,
        )
        (options.output / "run.json").write_text(
            json.dumps(
                {"session_id": creation.session_id, "run_id": creation.run_id}, indent=2
            )
        )
        training = creation.result()
        try:
            data = ConversationBatches(options.data, training=training)

            # These artifacts are available before the first update.
            training.plans.report().result().download(
                options.output / "plans.html"
            ).result()
            training.plans.download(options.output / "plans.lm").result()
            (options.output / "training-config.json").write_text(
                json.dumps(training.get_config().to_dict(), indent=2) + "\n"
            )

            table = CommandTable(show_supervised=True)
            batches = iter(data)
            if options.repeat_first_batch:
                batches = repeat(next(batches))
            results, pending = [], None
            for step in range(options.steps):
                batch = next(batches)
                validation = training.validate_batch(batch).result()
                following = training.step(
                    batch,
                    optim={"lr": 0.00001},
                    runtime_trace=step == options.steps - 1,
                )
                table.track(
                    "step",
                    following,
                    batch=text_batch_statistics(batch),
                    planned_seconds=validation.estimated_seconds,
                )
                # Submit this batch before waiting for the previous result.
                if pending is not None:
                    results.append(pending.result())
                pending = following
            results.append(pending.result())
            results[-1].traces[0].download_report(
                options.output / "traces/runtime.html"
            ).result()
            (options.output / "results.json").write_text(
                json.dumps([result.record.to_dict() for result in results], indent=2)
                + "\n"
            )
        finally:
            training.close().result()
    print(f"Reports and saved Plans: {options.output.resolve()}")


def main():
    train("qwen35_9b_full", device_gib=24)


if __name__ == "__main__":
    main()
