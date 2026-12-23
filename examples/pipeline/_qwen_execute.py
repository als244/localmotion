"""Collect Runtime on every rank and optional Nsight captures on selected ranks."""

import argparse
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

from examples.data.text import TokenBatches
from examples.pipeline._profiling import parse_profile_args
from examples.pipeline._qwen_moe import NODES, worker_resources
from localmotion_client import Execution, ServiceClient


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_runtime(result, output, ranks):
    if result.artifact_issues or len(result.traces) != ranks:
        raise RuntimeError(f"Incomplete runtime trace {result.artifact_issues}")
    for rank, trace in enumerate(result.traces):
        name = "runtime.html" if rank == 0 else f"ranks/rank-{rank}.html"
        trace.download_report(output / name).result()
        trace.download(output / "raw" / f"rank-{rank}.zip").result()


def save_profiles(training, directory, ranks):
    directory.mkdir()
    deadline = monotonic() + 360
    issues = []
    for rank in ranks:
        capture = training.profiler_capture(rank=rank).result()
        while capture.record.status == "pending" and monotonic() < deadline:
            sleep(1)
            capture = training.profiler_capture(rank=rank).result()
        save_json(directory / f"rank-{rank}.json", capture.record.to_dict())
        if capture.record.status != "ready" or capture.report is None:
            issues.append(f"rank {rank} {capture.record.status} {capture.record.error}")
        else:
            capture.report.download(directory / f"rank-{rank}.nsys-rep").result()
    if issues:
        raise RuntimeError("Missing profiler captures for " + ", ".join(issues))


def run_updates(
    service,
    *,
    sequence_length,
    tokens,
    nodes,
    plans,
    data,
    output,
    node_count=NODES,
    ordinary_steps=10,
    profile=False,
    profile_ranks=None,
    profile_nodes=None,
    plan_name=None,
    execution=None,
):
    """Replay one plan from the base checkpoint, keeping one update queued."""
    if ordinary_steps < 1:
        raise ValueError("At least one ordinary step is required")
    workers = worker_resources(nodes, node_count=node_count)
    trace_step = ordinary_steps + 1
    captures = ()
    profiler = None
    if profile:
        selection = {}
        if profile_ranks is not None:
            selection["ranks"] = (
                "all" if profile_ranks == "all" else list(profile_ranks)
            )
        if profile_nodes is not None:
            selection["nodes"] = list(profile_nodes)
        captures = Execution(profiler=selection).profiler_ranks(
            [worker.node for worker in workers]
        )
        if not captures:
            raise ValueError("Select at least one profiler rank")
        # Send the same explicit IDs we download, even to a service whose
        # default collector selection differs.
        profiler = {"start_step": trace_step + 1, "num_steps": 2, "ranks": captures}
    elif profile_ranks is not None or profile_nodes is not None:
        raise ValueError("Profiler selection requires profile=True")
    steps = trace_step + (2 if profile else 0)
    batches = TokenBatches(data, sequence_length, tokens // sequence_length)
    if len(batches) < steps:
        raise ValueError(f"Need {steps} full updates, found {len(batches)}")
    output.mkdir(parents=True, exist_ok=False)
    training = service.create_training_client(
        plans=plans,
        plan_name=plan_name,
        worker_resources=workers,
        checkpoint_path=os.environ.get("QWEN_CHECKPOINT"),
        execution=replace(execution or Execution(), profiler=profiler),
        progress=True,
    ).result()
    records = []
    try:
        save_json(output / "training-config.json", training.get_config().to_dict())

        def submit(update):
            return training.step(
                batches[update - 1],
                optim={"lr": 1e-5},
                runtime_trace=update == trace_step,
            )

        pending = submit(1)
        for update in range(1, steps + 1):
            following = submit(update + 1) if update < steps else None
            result = pending.result()
            pending = following
            if not math.isfinite(result.loss) or result.completed_updates != update:
                raise RuntimeError(f"Invalid training result at update {update}")
            records.append(result.record.to_dict())
            save_json(output / "results.json", records)
            print(
                f"Update {update} loss={result.loss:.6f} "
                f"execution={result.execution_seconds:.3f}s",
                flush=True,
            )
            if update == trace_step:
                # The later profiler window can take minutes to finalize.
                # Keep the training trace even if that separate capture fails.
                save_runtime(result, output, len(workers))
    finally:
        training.close().result()

    if captures:
        save_profiles(training, output / "nsys", captures)


def execute_cli(
    train, output, description, *, node_count=NODES, default_data="data/fineweb-qwen35"
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--nodes", nargs=node_count, required=True)
    parser.add_argument("--plans", type=Path, default=output / "plans.lm")
    parser.add_argument("--plan", help="Select a named entry in the plan archive")
    parser.add_argument("--output", type=Path, default=output / "execution")
    parser.add_argument("--ordinary-steps", type=int, default=10)
    args = parse_profile_args(parser, optional=True)
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as service:
        train(
            service,
            nodes=args.nodes,
            plans=args.plans,
            plan_name=args.plan,
            data=Path(os.environ.get("QWEN_DATA", default_data)),
            output=args.output,
            ordinary_steps=args.ordinary_steps,
            profile=args.profile,
            profile_ranks=args.profile_ranks,
            profile_nodes=args.profile_nodes,
        )
