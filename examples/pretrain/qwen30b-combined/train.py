"""Execute plans.lm, trace update 51, then capture updates 52 and 53 in Nsight."""

from time import monotonic

from corpus import batches
from job_service import local_client
from reports import save_json, save_profiler_captures, save_runtime
from settings import EXECUTION, PREPARATION

from localmotion_client import Execution

REGULAR_STEPS = 50
RUNTIME_STEP = REGULAR_STEPS + 1
PROFILER_START = RUNTIME_STEP + 1
PROFILER_STEPS = 2


def main():
    if (EXECUTION / "results.json").exists():
        raise FileExistsError("Choose a fresh output directory for a new training run")
    records = []
    with local_client() as client:
        capture = Execution(
            profiler={"start_step": PROFILER_START, "num_steps": PROFILER_STEPS}
        )
        started = monotonic()
        training = client.create_training_client(
            plans=PREPARATION / "plans.lm", execution=capture, progress=True
        ).result()
        print(f"Training ready in {monotonic() - started:.1f}s", flush=True)
        try:
            config = training.get_config()
            save_json(EXECUTION / "training-config.json", config.to_dict())
            data = batches(config.batches[0])
            total_steps = REGULAR_STEPS + 1 + PROFILER_STEPS

            def submit(step):
                return training.step(
                    next(data), optim={"lr": 1e-5}, runtime_trace=step == RUNTIME_STEP
                )

            print(f"Submitting first step at {monotonic() - started:.1f}s", flush=True)
            pending_step = submit(1)
            for step in range(1, total_steps + 1):
                next_step = submit(step + 1) if step < total_steps else None
                result = pending_step.result()
                pending_step = next_step
                if step == 1:
                    print(
                        f"First step completed at {monotonic() - started:.1f}s",
                        flush=True,
                    )
                records.append(result.record.to_dict())
                save_json(EXECUTION / "results.json", records)
                print(
                    f"Step {step} loss={result.loss:.6f} "
                    f"execution={result.execution_seconds:.2f}s",
                    flush=True,
                )
                if step == RUNTIME_STEP:
                    traced_step = result
        finally:
            training.close().result()
        save_runtime(traced_step)
        save_profiler_captures(training)


if __name__ == "__main__":
    main()
