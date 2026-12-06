"""Exercise the public checkpoint example twice against a live service."""

from dataclasses import dataclass
from threading import Event
from time import monotonic

from examples.advanced.checkpoint_resume import resume_training, save_progress, update
from localmotion_client.preparation import MeasurementConfig
from localmotion_client.schedules import WarmupCosine


@dataclass
class CompletedRun:
    run_id: str
    metrics: list
    evaluations: list
    checkpoint: object


def run_continuation(service, root, request, source, *, pieces, validation=None):
    identity = {
        "train": source.identity,
        "validation": validation.identity if validation is not None else None,
    }
    lr_sched = WarmupCosine(0.001, 0.0001, 1, 3) if validation is not None else None

    def run(training, cursor, directory):
        directory.mkdir()
        metrics, evaluations = [], []
        try:
            for index in range(cursor, 3):
                rate = lr_sched(index) if lr_sched else None
                started = monotonic()
                result, loss, seconds = update(
                    training,
                    source[index],
                    pieces=pieces,
                    optim={"lr": rate} if rate is not None else None,
                )
                assert (
                    result.outcome == "completed"
                    and result.completed_updates == index + 1
                )
                metrics.append(
                    dict(
                        step=index + 1,
                        loss=loss,
                        lr=rate,
                        execution_seconds=seconds,
                        client_elapsed_seconds=monotonic() - started,
                    )
                )
                scalars = {"train/loss": loss}
                if validation is not None:
                    evaluation = training.forward(
                        validation[0], outputs="metrics"
                    ).result()
                    evaluations.append(evaluation.loss)
                    scalars.update({"eval/loss": evaluation.loss, "train/lr": rate})
                training.log_metrics(scalars, request_id=result.request_id).result()
                checkpoint = save_progress(
                    training,
                    directory / f"step-{index + 1}.json",
                    next_update=index + 1,
                    data=identity,
                )
            report = directory / "training.html"
            training.report().result().download(report).result()
            assert report.stat().st_size > 100
        finally:
            training.close().result()

        route = f"/v1/runs/{training.session_id}/{training.run_id}"
        deadline = monotonic() + 30
        while True:
            response = service._transport.request("GET", route)
            assert response.status == 200
            if response.value.state == "closed":
                break
            assert response.value.state == "ready" and monotonic() < deadline
            Event().wait(0.02)
        return CompletedRun(training.run_id, metrics, evaluations, checkpoint)

    training = service.create_training_client(
        **request,
        measurement=MeasurementConfig(
            conditioning_seconds=0.001, measurement_seconds=0.002
        ),
    ).result()
    first = run(training, 0, root / "fresh")
    training, cursor = resume_training(
        service, root / "fresh/step-1.json", data=identity
    )
    assert cursor == 1
    resumed = run(training, cursor, root / "resumed")
    assert [row["step"] for row in first.metrics] == [1, 2, 3]
    assert [row["step"] for row in resumed.metrics] == [2, 3]
    for field in ("loss", "lr"):
        assert [row[field] for row in first.metrics[1:]] == [
            row[field] for row in resumed.metrics
        ]
    assert first.evaluations[1:] == resumed.evaluations
    return first, resumed
