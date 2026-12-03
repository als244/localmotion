"""Run plans.lm, trace update 51, and capture updates 52 and 53."""

import argparse
from time import monotonic

from corpus import batches
from della.service import job_client
from reports import save_json, save_profiler_captures, save_runtime
from settings import EXECUTION, PREPARATION

from localmotion import load_plans
from localmotion_client import Execution

REGULAR_STEPS = 50
RUNTIME_STEP = REGULAR_STEPS + 1
PROFILER_START = RUNTIME_STEP + 1
PROFILER_STEPS = 2


def main(layout):
    replicas = {"dp16": 1, "two-replicas": 2}[layout]
    bundle = PREPARATION / "plans.lm"
    schedules = [
        (plan.estimated_step_seconds, name)
        for name, plan in load_plans(bundle).items()
        if plan.settings["parallelism"]["num_replicas"] == replicas
        and plan.estimated_step_seconds is not None
    ]
    if not schedules:
        raise ValueError(f"No full-update {layout} plan in {bundle}")
    _, plan_name = min(schedules)
    directory = EXECUTION / layout
    if (directory / "results.json").exists():
        raise FileExistsError("Choose a fresh output directory for a new training run")
    records = []
    with job_client() as client:
        capture = Execution(
            profiler={"start_step": PROFILER_START, "num_steps": PROFILER_STEPS}
        )
        started = monotonic()
        training = client.create_training_client(
            plans=bundle, plan_name=plan_name, execution=capture, progress=True
        ).result()
        print(f"Training ready in {monotonic() - started:.1f}s", flush=True)
        try:
            config = training.get_config()
            save_json(directory / "training-config.json", config.to_dict())
            data = batches(config.batches[0])
            total_steps = REGULAR_STEPS + 1 + PROFILER_STEPS

            def submit(step):
                return training.step(
                    next(data), optim={"lr": 1e-5}, runtime_trace=step == RUNTIME_STEP
                )

            print(f"Submitting first step at {monotonic() - started:.1f}s", flush=True)
            pending_step = submit(1)
            for step in range(1, total_steps + 1):
                # Keep the next upload and packing ahead of the GPU workers.
                next_step = submit(step + 1) if step < total_steps else None
                result = pending_step.result()
                pending_step = next_step
                if step == 1:
                    print(
                        f"First step completed at {monotonic() - started:.1f}s",
                        flush=True,
                    )
                records.append(result.record.to_dict())
                save_json(directory / "results.json", records)
                print(
                    f"Step {step} loss={result.loss:.6f} "
                    f"execution={result.execution_seconds:.2f}s",
                    flush=True,
                )
                if step == RUNTIME_STEP:
                    traced_step = result
        finally:
            training.close().result()
        save_runtime(traced_step, directory)
        save_profiler_captures(training, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["dp16", "two-replicas"])
    main(parser.parse_args().layout)
