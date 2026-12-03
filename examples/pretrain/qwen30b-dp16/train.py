"""Execute plans.lm, trace update 51, then capture updates 52 and 53 in Nsight."""

import argparse
from time import monotonic

from corpus import batches
from della.service import job_client
from reports import save_json, save_nsight, save_runtime
from settings import EXECUTION, PREPARATION

from localmotion import load_plans
from localmotion_client import Execution

REGULAR_STEPS = 50
RUNTIME_STEP = REGULAR_STEPS + 1
NSIGHT_START = RUNTIME_STEP + 1
NSIGHT_STEPS = 2


def main(layout):
    replicas = {"dp16": 1, "two-replicas": 2}[layout]
    bundle = PREPARATION / "plans.lm"
    catalog = load_plans(bundle)
    names = [
        name
        for name, plan in catalog.items()
        if plan.settings["parallelism"]["num_replicas"] == replicas
        and plan.estimated_step_seconds is not None
        and not plan.alternative
    ]
    if len(names) != 1:
        raise ValueError(f"Expected one full-update {layout} plan, found {names}")
    directory = EXECUTION / layout
    if (directory / "results.json").exists():
        raise FileExistsError("Choose a fresh output directory for a new training run")
    records = []
    with job_client() as client:
        capture = Execution(
            nsys={
                "start_step": NSIGHT_START,
                "steps": NSIGHT_STEPS,
                "gpu_metrics": False,
            }
        )
        started = monotonic()
        training = client.create_training_client(
            plans=bundle, plan_name=names[0], execution=capture, progress=True
        ).result()
        print(f"Training ready in {monotonic() - started:.1f}s", flush=True)
        try:
            config = training.get_config()
            save_json(directory / "training-config.json", config.to_dict())
            data = batches(config.batches[0])
            total_steps = REGULAR_STEPS + 1 + NSIGHT_STEPS
            batch = next(data)
            for step in range(1, total_steps + 1):
                if step == 1:
                    print(
                        f"Submitting first step at {monotonic() - started:.1f}s",
                        flush=True,
                    )
                pending_step = training.step(
                    batch, optim={"lr": 1e-5}, runtime_trace=step == RUNTIME_STEP
                )
                if step < total_steps:
                    batch = next(data)
                result = pending_step.result()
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
                    save_runtime(result, directory)
        finally:
            training.close().result()
        save_nsight(training, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["dp16", "two-replicas"])
    main(parser.parse_args().layout)
