"""Fine-tune Inkling-2-Mini on eight 8K text sequences per optimizer update."""

import json
from itertools import repeat

from examples.data.text import TokenBatches
from localmotion_client import (
    SSH,
    BatchConfig,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
)
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics, text_build_candidates

from ._options import arguments


def train(name, *, device_gib, sequence_length, sequences_per_step, build_candidates):
    options = arguments(
        name,
        "fineweb-inkling",
        checkpoint="thinkingmachines/Inkling-2-Mini",
    )
    data = TokenBatches(
        options.data,
        sequence_length=sequence_length,
        sequences_per_step=sequences_per_step,
    )
    batches = repeat(data[0]) if options.repeat_first_batch else iter(data)
    service = (
        ServiceClient(options.url)
        if options.url
        else ServiceClient(ssh=SSH(options.host, options.port))
    )
    with service:
        creation = service.create_training_client(
            model=Model.from_pretrained(
                options.checkpoint, lora=LoRA(rank=32, alpha=32)
            ),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer(
                "adamw",
                precision={
                    "gradient_dtype": "float32",
                    "master_dtype": "float32",
                    "opt_state_dtype": "float32",
                },
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": sequence_length * sequences_per_step,
                    "max_sequence_length": sequence_length,
                    "max_sequences": sequences_per_step,
                }
            ),
            memory=Memory(device_gib=device_gib, spill_gib=64),
            build_candidates=build_candidates,
            operations={"step": ["metrics"]},
            progress=True,
        )
        (options.output / "run.json").write_text(
            json.dumps(
                {"session_id": creation.session_id, "run_id": creation.run_id}, indent=2
            )
            + "\n"
        )
        training = creation.result()
        try:
            training.plans.report().result().download(
                options.output / "plans.html"
            ).result()
            training.plans.download(options.output / "plans.lm").result()
            (options.output / "training-config.json").write_text(
                json.dumps(training.get_config().to_dict(), indent=2) + "\n"
            )
            table = CommandTable()
            results, pending = [], None
            for step in range(1, options.steps + 1):
                batch = next(batches)
                validation = training.validate_batch(batch).result()
                following = training.step(
                    batch, optim={"lr": 1e-4}, runtime_trace=step == options.steps
                )
                table.track(
                    "step",
                    following,
                    batch=text_batch_statistics(batch),
                    planned_seconds=validation.estimated_seconds,
                )
                if pending is not None:
                    results.append(pending.result())
                pending = following
            results.append(pending.result())
            results[-1].traces[0].download_report(
                options.output / "traces/runtime.html"
            ).result()
            (options.output / "results.json").write_text(
                json.dumps([r.record.to_dict() for r in results], indent=2) + "\n"
            )
        finally:
            training.close().result()


def train_8k(name, *, device_gib):
    train(
        name,
        device_gib=device_gib,
        sequence_length=8192,
        sequences_per_step=8,
        build_candidates=text_build_candidates(microbatch_tokens=[8192, 16384, 32768]),
    )


def main():
    train_8k("inkling2_mini_lora", device_gib=30)


if __name__ == "__main__":
    main()
