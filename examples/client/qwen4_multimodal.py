"""Train Qwen4-35B-A3B LoRA on batches of local images, video and text.

Run with python -m examples.client.qwen4_multimodal. See the batch format
and sizing example in docs/examples/qwen4-multimodal.md.
"""

import json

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
from localmotion_client.messages import Image, Video, message_batch
from localmotion_client.vision import image_text_build_candidates

from ._options import arguments

# One microbatch per update. Both size and sequence length count decoder
# rows after visual encoding, template expansion and next-token shifting.
ROWS = 8192
VISUAL_ROWS = 7168
SEGMENTS = 32  # one per still or pair of sampled video frames
SEQUENCES = 32


def load_batch(path):
    """Read one JSON batch. Attachment paths are relative to its directory."""
    root = path.resolve().parent

    def attachment(part):
        if isinstance(part, str):
            return part
        if not isinstance(part, dict) or set(part) not in ({"image"}, {"video"}):
            raise ValueError("expected text, an image or a video")
        kind, filename = next(iter(part.items()))
        source = (root / filename).resolve()
        if not source.is_relative_to(root):
            raise ValueError("attachments must be inside the batch directory")
        return (Image if kind == "image" else Video).from_file(source)

    def conversation(row):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("content"), list)
            or not isinstance(row.get("answer"), str)
            or not row["answer"].strip()
        ):
            raise ValueError("expected an ordered content list and a text answer")
        return [
            {"role": "user", "content": [attachment(p) for p in row["content"]]},
            {"role": "assistant", "content": row["answer"]},
        ]

    return message_batch(conversation(row) for row in json.loads(path.read_text()))


def main():
    options = arguments(
        "qwen4_multimodal", "qwen4-media", checkpoint="Qwen/Qwen4-35B-A3B"
    )
    paths = sorted(options.data.glob("batch-*.json"))
    needed = 1 if options.repeat_first_batch else options.steps
    if len(paths) < needed:
        raise ValueError(
            f"expected at least {needed} batch-*.json files in {options.data}"
        )
    batches = map(load_batch, paths)
    first = next(batches)

    service = (
        ServiceClient(options.url)
        if options.url
        else ServiceClient(ssh=SSH(options.host, options.port))
    )
    with service:
        creation = service.create_training_client(
            model=Model.from_pretrained(
                options.checkpoint,
                config={"input_preset": "image_video_text"},
                lora=LoRA(rank=32, alpha=32),
            ),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer(
                "adamw",
                precision={
                    "gradient_dtype": "bfloat16",
                    "master_dtype": "bfloat16",
                    "opt_state_dtype": "bfloat16",
                    "parameter_rounding": "stochastic",
                    "opt_state_rounding": "stochastic",
                },
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": ROWS,
                    "max_sequence_length": ROWS,
                    "max_sequences": SEQUENCES,
                    "visual_capacity": VISUAL_ROWS,
                    "max_images": SEGMENTS,
                }
            ),
            build_candidates=image_text_build_candidates(
                microbatch_tokens=[ROWS],
                max_sequence_length=ROWS,
                max_sequences_per_microbatch=SEQUENCES,
                visual_capacity=VISUAL_ROWS,
                max_images=SEGMENTS,
            ),
            memory=Memory(device_gib=24, spill_gib=112),
            progress=True,
        )
        output = options.output
        (output / "run.json").write_text(
            json.dumps(
                {"session_id": creation.session_id, "run_id": creation.run_id}, indent=2
            )
        )
        training = creation.result()
        try:
            training.plans.report().result().download(output / "plans.html").result()
            training.plans.download(output / "plans.lm").result()
            (output / "training-config.json").write_text(
                json.dumps(training.get_config().to_dict(), indent=2) + "\n"
            )
            records = []
            for step in range(options.steps):
                batch = (
                    first if step == 0 or options.repeat_first_batch else next(batches)
                )
                # The service renders the chat template and supervises the final answer.
                result = training.step(
                    batch, optim={"lr": 1e-5}, runtime_trace=step == options.steps - 1
                ).result()
                print(f"Update {result.completed_updates}  loss {result.loss:.5f}")
                records.append(result.record.to_dict())
            (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
            result.traces[0].download_report(output / "traces/runtime.html").result()
        finally:
            training.close().result()
    print(f"Reports and saved Plans in {output.resolve()}")


if __name__ == "__main__":
    main()
