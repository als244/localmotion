"""Run a FineWeb-Edu update from saved plans and trace its measured timeline."""

from examples.training.text_data import TokenBatches

from .service import local_client

if __name__ == "__main__":
    data = TokenBatches(
        "data/fineweb-qwen3", sequence_length=4096, sequences_per_step=512
    )
    with local_client() as service:
        saved = service.artifacts.upload("plans.lm").result()
        training = service.create_training_client(plans=saved).result()
        try:
            result = training.step(
                data[0], optim={"lr": 1e-5}, runtime_trace=True
            ).result()
            print(result.completed_updates, result.loss)
            result.traces[0].download_report("traces/runtime.html").result()
        finally:
            training.close().result()
