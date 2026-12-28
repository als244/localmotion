"""Pretrain the Qwen3.5-0.8B text decoder on FineWeb-Edu with one GPU."""

import argparse
import math
import os
from contextlib import contextmanager
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

import numpy as np

from localmotion import plan_training, write_memory_report
from localmotion.server import Allocation, BearerTokens, Server
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
    Weights,
)
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch, text_batch_statistics

LENGTH = 2048
SEQUENCES = 8
TOKENS = SEQUENCES * LENGTH


def fineweb_tokens():
    """Read just the beginning of the text column of a pinned Parquet shard."""
    import pyarrow.parquet as parquet
    from huggingface_hub import HfFileSystem
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17"
    )
    with HfFileSystem().open(
        "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet",
        "rb",
        revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    ) as shard:
        for rows in parquet.ParquetFile(shard).iter_batches(
            batch_size=128, columns=["text"]
        ):
            encoded = tokenizer(rows[0].to_pylist(), add_special_tokens=False)
            for document in encoded["input_ids"]:
                yield from document
                yield tokenizer.eos_token_id


def prepare(service, output, device_gib):
    print("Building and measuring 4K and 8K microbatches on your GPU…", flush=True)
    prepared = service.prepare_training(
        model=Model(
            "qwen35", config={"preset": "0.8b"}, initialize=Weights.random(seed=0)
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
                "token_capacity": TOKENS,
                "max_sequence_length": LENGTH,
                "max_sequences": SEQUENCES,
            }
        ),
        build_candidates=BuildCandidates(microbatch_sizes=[4096, 8192]),
        memory=Memory(device_gib=device_gib, spill_gib=24),
    ).result()
    measurements = output / "measurements.lm"
    prepared.export().result().download(measurements).result()

    print(
        f"Planning at {device_gib:g} GiB and comparing other budgets on CPU…",
        flush=True,
    )
    plans = plan_training(
        measurements, output / "plans.lm", report=output / "plans.html"
    )
    sweep = write_memory_report(
        measurements,
        output / "memory.html",
        device_gib=[4, 6, 8, 10, 12, 16],
        reference_plan=plans,
        title="Qwen3.5-0.8B pretraining",
    )
    return plans, sweep.seconds[device_gib]


def train(training, tokens, steps, planned_seconds, report):
    table = CommandTable()

    def submit(step):
        # One extra token supplies the final target of each window.
        start = step * TOKENS
        batch = text_batch(
            tokens[i : i + LENGTH + 1] for i in range(start, start + TOKENS, LENGTH)
        )
        future = training.step(
            batch, optim={"lr": 1e-4}, runtime_trace=step == steps - 1
        )
        return table.track(
            "step",
            future,
            batch=text_batch_statistics(batch),
            planned_seconds=planned_seconds,
        )

    # Keep one batch queued while the previous update runs.
    pending = submit(0)
    for step in range(1, steps + 1):
        following = submit(step) if step < steps else None
        result = pending.result()
        if result.loss is None or not math.isfinite(result.loss):
            raise RuntimeError(f"Invalid loss at update {step}")
        pending = following
    result.traces[0].download_report(report).result()


@contextmanager
def local_service(root):
    # Avoid parallelizing every small copy during weight initialization.
    environment = dict(os.environ)
    environment.setdefault("OMP_NUM_THREADS", "1")
    token = token_hex(32)
    server = Server(
        service_root=root,
        allocation=Allocation(environment),
        authentication=BearerTokens({token: "quickstart"}),
    )
    with server.start(port=0):
        host, port = server.address
        with ServiceClient(f"http://{host}:{port}", token=token) as service:
            yield service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-gib",
        type=float,
        default=8,
        help="GPU planning budget in GiB (default 8)",
    )
    parser.add_argument(
        "--steps", type=int, default=5, help="Training updates (default 5)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/quickstart"),
        help="Directory for reports and archives (default runs/quickstart)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.device_gib) or args.device_gib <= 0 or args.steps < 1:
        parser.error("--device-gib and --steps must be positive")

    print("Loading the Qwen3.5 tokenizer and a sample of FineWeb-Edu…", flush=True)
    tokens = np.fromiter(
        fineweb_tokens(), dtype=np.int64, count=args.steps * TOKENS + 1
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as directory:
        output = Path(directory)
        with local_service(output / "service") as service:
            plans, seconds = prepare(service, output, args.device_gib)
            print("Starting training…", flush=True)
            training = service.create_training_client(plans=plans).result()
            try:
                train(training, tokens, args.steps, seconds, output / "runtime.html")
            finally:
                training.close().result()

        for name in (
            "measurements.lm",
            "plans.lm",
            "memory.html",
            "plans.html",
            "runtime.html",
        ):
            (output / name).replace(args.output / name)
    print(f"Open memory.html, plans.html and runtime.html in {args.output.resolve()}")


if __name__ == "__main__":
    main()
