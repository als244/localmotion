"""Run the public Qwen4 decoder and save optional numerical reference snapshots."""

import argparse
import hashlib
import json
import math
import secrets
import shutil
import tempfile
import time
from pathlib import Path

import torch

from examples.pipeline.qwen4.settings import last_two_parameters
from localmotion import build_training, load_plans, plan_training
from localmotion.server import BearerTokens, Server, ServerLimits
from localmotion_client import (
    BatchConfig,
    Execution,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    PlanCandidates,
    ServiceClient,
    TrainingSetup,
)
from localmotion_client.preparation import MeasurementConfig, Policy
from localmotion_client.text import text_batch, text_build_candidates


def build(args):
    selection = (
        {"lora": LoRA(rank=16, alpha=16)}
        if args.mode == "lora"
        else {"trainable": last_two_parameters(final_block=39)}
    )
    dtype = "float32" if args.optimizer_precision == "fp32" else "bfloat16"
    precision = {
        key: dtype for key in ("gradient_dtype", "master_dtype", "opt_state_dtype")
    }
    if dtype == "bfloat16":
        precision.update(
            parameter_rounding="stochastic", opt_state_rounding="stochastic"
        )
    setup = TrainingSetup(
        model=Model.from_pretrained(str(args.model), **selection),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw", precision=precision),
        execution=Execution(max_staging_bytes=args.staging_mib << 20),
        operations={"step": ["metrics"]},
    )
    candidates = text_build_candidates(
        microbatch_tokens=[args.length],
        max_sequences_per_microbatch=1,
        max_sequence_length=args.length,
        projection_chunks=[args.chunk],
        moe_chunks=[args.chunk],
        linear_attention_head_chunks=[args.linear_attention_head_chunk_size],
        retention=[args.retention],
        partition=Policy(
            "localmotion/before_modules@1",
            {"patterns": args.before, "base": args.partition_base},
        )
        if args.before
        else None,
    )
    build_training(args.output / "builds.lm", setup, build_candidates=candidates)


def make_batch(args):
    ids = torch.load(args.tokens, weights_only=True).reshape(-1)
    needed = args.length * args.sequences
    if ids.numel() < needed + 1:
        raise ValueError(f"need {needed + 1} token IDs, found {ids.numel()}")
    return text_batch(
        [ids[i : i + args.length + 1].tolist() for i in range(0, needed, args.length)]
    )


def measure_and_plan(args, service):
    folder = args.output
    if not (folder / "measurements.lm").exists():
        service.measure_training(
            folder / "builds.lm",
            folder / "measurements.lm",
            measurement=MeasurementConfig(
                conditioning_seconds=0.004, measurement_seconds=0.008
            ),
        ).result(7200)
    plan_training(
        folder / "measurements.lm",
        folder / "plans.lm",
        global_batch=BatchConfig(
            limits={
                "token_capacity": args.length * args.sequences,
                "max_sequence_length": args.length,
                "max_sequences": args.sequences,
            }
        ),
        plan_candidates=PlanCandidates(
            memory=[Memory(device_gib=args.device_gib, spill_gib=args.spill_gib)]
        ),
        workers=8,
    )
    plan = next(iter(load_plans(folder / "plans.lm").values())).for_rank(0)
    (table,) = (group for group in plan.program.alias_groups if group.mapped_backing)
    assert table.mapped_backing == "host" and table.size_bytes == 40960917504
    assert not any(
        getattr(action, "alias_group_id", None) == table.alias_group_id
        and action.kind.value in ("fetch", "evict")
        for action in plan.schedule.actions
    )
    names = plan.program.bindings["task_names"]
    tasks = {task.task_id: task for task in plan.program.tasks}
    costs = plan.measured_program.task_measurements
    workspaces = {
        names.get(i.task_id, i.task_id): costs[
            tasks[i.task_id].measurement_id
        ].workspace_bytes
        for i in plan.timeline.task_intervals
        if tasks[i.task_id].measurement_id in costs
    }
    (folder / "memory.json").write_text(
        json.dumps({"plan": plan.summary, "tasks": workspaces}, indent=2)
    )


def collect_snapshot(handle, folder, name, args, storage):
    if args.match_initial is None:
        handle.download(folder / name).result(1800)
        return
    from .compare import snapshot_sample
    from .weights import RankArchive

    (rank,) = handle.manifest().result(300).ranks
    with (
        storage.artifacts("owner") as store,
        store.local_path(rank.archive) as location,
    ):
        # The harness owns this in-process service. Read the committed export
        # in place so sampling never needs a second complete optimizer snapshot.
        with location.open("rb") as blob:
            if hashlib.file_digest(blob, "sha256").hexdigest() != rank.archive.sha256:
                raise ValueError(f"rank export digest differs for {name}")
        archive = RankArchive(location)
        if name == "initial":
            expected = RankArchive(args.match_initial)
            if set(archive.rows) != set(expected.rows):
                raise ValueError("initial archive names differ")
            for key in archive.rows:
                left, right = archive.tensor(key), expected.tensor(key)
                if (
                    left.shape != right.shape
                    or left.dtype != right.dtype
                    or not torch.equal(left, right)
                ):
                    raise ValueError(f"initial weights differ for {key}")
            (folder / "matched-initial.json").write_text(
                json.dumps(
                    {"archive": str(args.match_initial), "tensors": len(archive.rows)}
                )
            )
        else:
            torch.save(snapshot_sample(archive), folder / f"{name}.pt")


def run(args, service, storage):
    folder = args.output
    batch = make_batch(args)
    training = service.create_training_client(plans=folder / "plans.lm").result(3600)
    records = []
    try:
        if args.snapshots or args.match_initial:
            collect_snapshot(
                training.export_weights(weights="master").result(1200),
                folder,
                "initial",
                args,
                storage,
            )
        for i in range(args.updates + 1):
            rate = args.lr if i < args.updates else 0.0
            start = time.perf_counter()
            result = training.step(
                batch, optim={"lr": rate, "weight_decay": 0.0, "eps": args.eps}
            ).result(3600)
            assert math.isfinite(result.loss)
            records.append(
                dict(
                    loss=result.loss,
                    lr=rate,
                    eps=args.eps,
                    seconds=time.perf_counter() - start,
                )
            )
            print("step", i + 1, records[-1], flush=True)
            (folder / "updates.json").write_text(json.dumps(records, indent=2))
            if (args.snapshots or args.match_initial) and rate:
                collect_snapshot(
                    training.save_checkpoint(weights="master").result(1800),
                    folder,
                    f"step-{i + 1}",
                    args,
                    storage,
                )
    finally:
        training.close().result(300)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["build", "prepare", "run"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=Path)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--sequences", type=int, default=1)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--linear-attention-head-chunk-size", type=int, default=0)
    p.add_argument(
        "--retention",
        choices=("cost-input", "cost-attention", "attention-input"),
        default="cost-attention",
    )
    p.add_argument("--before", action="append", default=[])
    p.add_argument("--partition-base", choices=("auto", "whole"), default="auto")
    p.add_argument("--mode", choices=("lora", "last-two"), default="lora")
    p.add_argument(
        "--optimizer-precision", choices=("fp32", "bf16-stochastic"), default="fp32"
    )
    p.add_argument("--device-gib", type=float, default=29)
    p.add_argument("--spill-gib", type=float, default=165)
    p.add_argument(
        "--staging-mib", type=int, default=2048, help="Host staging size at Build."
    )
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--eps", type=float, default=1e-8)
    snapshots = p.add_mutually_exclusive_group()
    snapshots.add_argument("--snapshots", action="store_true")
    snapshots.add_argument(
        "--match-initial",
        type=Path,
        help="Verify initial weights and sample 4,096 entries per master and moment.",
    )
    p.add_argument(
        "--scratch",
        type=Path,
        help="Directory for temporary service data and downloads.",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "build":
        build(args)
    else:
        token = secrets.token_urlsafe(32)
        with (
            tempfile.TemporaryDirectory(dir=args.scratch or args.output) as tmp,
            Server(
                service_root=Path(tmp),
                authentication=BearerTokens({token: "owner"}),
                limits=ServerLimits(
                    job_host_bytes=128 << 20, request_host_bytes=32 << 20
                ),
            ) as server,
        ):
            server.start(port=0)
            with ServiceClient(
                f"http://127.0.0.1:{server.address[1]}", token=token
            ) as service:
                if args.phase == "prepare":
                    try:
                        measure_and_plan(args, service)
                    except Exception:
                        logs = args.output / "preparation-logs"
                        for log in Path(tmp).rglob("*.log"):
                            dest = logs / log.relative_to(tmp)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(log, dest)
                        raise
                elif args.tokens:
                    run(args, service, server._storage)
                else:
                    p.error("run requires --tokens")


if __name__ == "__main__":
    main()
