"""Fine-tune for four updates. Save losses, reports, and the trained adapter weights."""

from corpus import batches
from job_service import local_client
from reports import save_json, save_profiler_captures, save_runtime
from settings import EXECUTION, PREPARATION, STEPS

from localmotion_client import Execution
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics


def main():
    if (EXECUTION / "results.json").exists():
        raise FileExistsError(
            "Move the previous execution artifacts before a fresh run"
        )
    execution = Execution(profiler={"start_step": 3, "num_steps": 2})
    records = []
    table = CommandTable(show_supervised=True)
    data = iter(batches())
    with local_client() as service:
        training = service.create_training_client(
            plans=PREPARATION / "plans.lm", execution=execution, progress=True
        ).result()
        try:
            save_json(
                EXECUTION / "training-config.json", training.get_config().to_dict()
            )

            def submit(update):
                batch = next(data)
                pending_step = training.step(
                    batch, optim={"lr": 1e-5}, runtime_trace=update == 2
                )
                table.track("step", pending_step, batch=text_batch_statistics(batch))
                return pending_step

            pending_step = submit(1)
            for update in range(1, STEPS + 1):
                # Supply the next batch while this update is still executing.
                next_step = submit(update + 1) if update < STEPS else None
                result = pending_step.result()
                if update == 2:
                    traced = result
                records.append(result.record.to_dict())
                save_json(EXECUTION / "results.json", records)
                pending_step = next_step
            export = training.export_weights(name="glm53-lora")
        finally:
            training.close().result()

        save_runtime(traced)
        save_profiler_captures(training)
        export.result().download(EXECUTION / "lora-weights").result()


if __name__ == "__main__":
    main()
