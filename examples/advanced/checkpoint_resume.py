"""Accumulate gradients, evaluate Llama 3 and continue from a saved checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.data.text import TokenBatches, validate_vocabulary
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
    TrainingSetup,
    Weights,
)
from localmotion_client.artifacts import ArtifactRef
from localmotion_client.schedules import WarmupCosine


def llama_workload(*, preset, sequence_length, sequences_per_step, memory):
    return TrainingSetup(
        model=Model(
            "llama3",
            config={"preset": preset, "architecture": {"max_seq_len": sequence_length}},
            precision={"compute_dtype": "bfloat16", "grad_dtype": "float32"},
            initialize=Weights.random(seed=0),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "float32",
                "opt_state_dtype": "float32",
                "master_dtype": "float32",
            },
        ),
        global_batch=BatchConfig(
            limits={
                "token_capacity": sequence_length * sequences_per_step,
                "max_sequence_length": sequence_length,
                "max_sequences": sequences_per_step,
            }
        ),
        memory=memory,
        operations={"forward_backward": ["metrics"], "forward": ["metrics"]},
    )


def update(training, batch, *, pieces=1, optim=None, grad_scale=None):
    """Apply one update. Return its result, scaled loss and total execution time."""
    if not 1 <= pieces <= len(batch):
        raise ValueError("pieces must be between one and the number of input records")
    controls = {}
    if optim is not None:
        controls["optim"] = optim
    if grad_scale is not None:
        controls["grad_scale"] = grad_scale
    scale = 1 if grad_scale is None else grad_scale
    if pieces == 1:
        result = training.step(batch, **controls).result()
        return result, result.loss * scale, result.execution_seconds

    # Each contribution uses the original global batch weights.
    losses, durations = [], []
    for part in range(pieces):
        start = part * len(batch) // pieces
        stop = (part + 1) * len(batch) // pieces
        contribution = training.forward_backward(batch[start:stop]).result()
        losses.append(contribution.loss)
        durations.append(contribution.execution_seconds)
    result = training.optim_step(**controls).result()
    durations.append(result.execution_seconds)
    seconds = None if None in durations else sum(durations)
    return result, sum(losses) * scale, seconds


def save_progress(training, path, *, next_update, data):
    checkpoint = training.save_checkpoint(
        name=f"after-{next_update}", metadata={"next_update": next_update, "data": data}
    ).result()
    # Publish the new reference only after both the checkpoint and file are complete.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        reference = Path(staging) / "checkpoint.json"
        reference.write_text(json.dumps(checkpoint.reference.to_dict()) + "\n")
        reference.replace(path)
    return checkpoint


def resume_training(service, path, *, data):
    checkpoint = service.artifact(ArtifactRef.from_dict(json.loads(path.read_text())))
    info = checkpoint.manifest().result().info
    metadata = info.to_dict()["metadata"]
    if (
        metadata.get("next_update") != info.completed_updates
        or metadata.get("data") != data
    ):
        raise ValueError("checkpoint data or progress differs")
    training = service.create_training_client(
        plans=info.plans, checkpoint=checkpoint
    ).result()
    return training, info.completed_updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Llama-tokenized train.bin and val.bin")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--steps", type=int, default=3, help="total updates including restored updates"
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint.json"))
    parser.add_argument(
        "--resume", type=Path, help="checkpoint reference saved by a previous run"
    )
    args = parser.parse_args()

    train = TokenBatches(args.data, sequence_length=4096, sequences_per_step=4)
    validation = TokenBatches(
        args.data, sequence_length=4096, sequences_per_step=4, split="val"
    )
    data = {"train": train.identity, "validation": validation.identity}
    if not 1 <= args.steps <= len(train):
        parser.error("--steps must fit the training corpus")
    # Keep the same schedule across invocations, including after resume.
    lr_sched = WarmupCosine(0.0003, 0.00003, 1, 10)
    with ServiceClient(args.url) as service:
        if args.resume:
            training, cursor = resume_training(service, args.resume, data=data)
        else:
            workload = llama_workload(
                preset="1b",
                sequence_length=4096,
                sequences_per_step=4,
                memory=Memory(24, 64),
            )
            preview = service.describe_training(
                config=workload,
                build_candidates=BuildCandidates(microbatch_sizes=[4096, 8192]),
            ).result()
            validate_vocabulary(preview, train, validation)
            training = service.create_training_client(config=preview.config).result()
            cursor = 0
        try:
            if cursor > args.steps:
                parser.error("--steps precedes the saved update")
            for index in range(cursor, args.steps):
                result, loss, _ = update(
                    training, train[index], pieces=2, optim={"lr": lr_sched(index)}
                )
                if (
                    result.outcome != "completed"
                    or result.completed_updates != index + 1
                ):
                    raise RuntimeError("worker did not complete the expected update")
                evaluation = training.forward(validation[0], outputs="metrics").result()
                print(
                    f"Update {result.completed_updates}  loss {loss:.4f}  "
                    f"validation {evaluation.loss:.4f}"
                )
                save_progress(
                    training,
                    args.checkpoint,
                    next_update=result.completed_updates,
                    data=data,
                )
        finally:
            training.close().result()


if __name__ == "__main__":
    main()
