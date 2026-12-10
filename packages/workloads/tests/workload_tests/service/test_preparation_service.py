"""Real target measurements exported over the public API to CPU planning."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("reuse", [False, True, "local"])
def test_public_measurement_exports_all_cases_to_cpu_planning(tmp_path, reuse):
    import torch

    from workload_tests.service.test_regression_service import initialized

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    (tmp_path / "setup.json").write_text(
        json.dumps(
            {
                "client_script": "_preparation_service_client.py",
                "model_description": "Regression measured at sizes 4 and 8",
                "oracle_description": "Original phase hashes and actual CPU replanning",
                "reuse": reuse,
                "guard_measurement_reuse": reuse,
                "local_planning": reuse == "local",
                "planner_python": os.environ.get(
                    "LOCALMOTION_DEMO_PLANNER_PYTHON", sys.executable
                ),
                "initial": {
                    name: value.detach().tolist()
                    for name, value in initialized().named_parameters()
                },
            }
        )
    )
    server = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parent / "helpers/_catalog_service_server.py"),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=720,
    )
    (tmp_path / "server.stdout").write_text(server.stdout)
    (tmp_path / "server.stderr").write_text(server.stderr)
    assert server.returncode == 0, server.stdout + server.stderr
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert (
        receipt["all_server_claims_released"] and receipt["all_client_claims_released"]
    )
    assert receipt["captures"] >= 2
    if reuse:
        assert receipt["reused_training"] and len(receipt["whole_split_oracles"]) == 2
    if reuse == "local":
        assert receipt["local_planning"]["framework_free"]
        assert receipt["native_saved_plan_resume"]
    destination = tmp_path / "measurements.lm"
    if host := os.environ.get("LOCALMOTION_DEMO_CLIENT_HOST"):
        copied = subprocess.run(
            ["scp", f"{host}:{receipt['archive']}", str(destination)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert copied.returncode == 0, copied.stderr
    else:
        shutil.copyfile(receipt["archive"], destination)
    with destination.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == receipt["artifact"]["sha256"]
        )
    planned = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parent / "helpers/_plan_measurement_export.py"),
            str(tmp_path),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    (tmp_path / "planning.stdout").write_text(planned.stdout)
    (tmp_path / "planning.stderr").write_text(planned.stderr)
    assert planned.returncode == 0, planned.stdout + planned.stderr
    assert json.loads(planned.stdout)["planned_captures"] == receipt["captures"]


@pytest.mark.cuda
@pytest.mark.slow
def test_separate_phases_use_saved_build_and_planning_budget(tmp_path, monkeypatch):
    import math
    from dataclasses import replace

    import numpy as np
    import torch

    from localmotion import (
        PlanningInputs,
        build_training,
        load_plans,
        parameter_summary,
        plan_training,
    )
    from localmotion.planning.memory_search.algorithm import SearchOptions
    from localmotion.server import BearerTokens, Server
    from localmotion.training.preparation import setup
    from localmotion.training.preparation.phases import job
    from localmotion_client import (
        BatchConfig,
        BuildCandidates,
        Datum,
        Memory,
        Model,
        Objective,
        Optimizer,
        PlanCandidates,
        ServiceClient,
        TrainingSetup,
        Weights,
    )
    from localmotion_client.preparation import MeasurementConfig

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.chdir(tmp_path)
    workload = TrainingSetup(
        model=Model("regression", initialize=Weights.random(seed=0)),
        objective=Objective("weighted_squared_error"),
        optimizer=Optimizer(
            "adamw",
            precision={"gradient_dtype": "float32", "opt_state_dtype": "float32"},
        ),
    )
    inventory = parameter_summary(workload)
    expected_summary = {
        "total": inventory.total_parameters,
        "trainable": inventory.trainable_parameters,
        "text": str(inventory),
    }

    def report_summary(path):
        payload = path.read_text().split(
            '<script id="data" type="application/json">', 1
        )
        return json.loads(payload[1].split("</script>", 1)[0])["parameter_summary"]

    # A compatible installation can measure the captured Programs across commits.
    engine, client = setup.setup_sources()
    with monkeypatch.context() as capture:
        capture.setattr(
            setup,
            "setup_sources",
            lambda: (
                replace(engine, digest="a" * 64),
                replace(client, digest="b" * 64),
            ),
        )
        build_training(
            settings=workload, build_candidates=BuildCandidates(microbatch_sizes=[4, 8])
        )
    launches = []
    run_phases = job.run_phases

    def observe(*args, **kwargs):
        launches.append(tuple(kwargs["phases"]))
        return run_phases(*args, **kwargs)

    monkeypatch.setattr(job, "run_phases", observe)
    auth = BearerTokens({"t" * 32: "trainer"})
    timing = MeasurementConfig(conditioning_seconds=0.001, measurement_seconds=0.002)
    with Server(
        service_root=tmp_path / "measurement-service", authentication=auth
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}",
            token="t" * 32,
            max_connections=1,
            max_pending_requests=1,
        ) as service:
            assert service.measure_training(measurement=timing).result(300) == Path(
                "measurements.lm"
            )
    assert launches == [("measure", "communicate")]
    measured = PlanningInputs.load()
    assert measured.config.batches == ()
    assert measured.config.preparation.measurement == timing
    assert {case.microbatch_size for case in measured.config.preparation.cases} == {
        4,
        8,
    }
    memory = Memory(2, 0.0625)
    # Both updates require a full measured microbatch. The larger one repeats it.
    with pytest.raises(ValueError, match="requires global_batch"):
        plan_training()
    plans_by_size = {}
    for size in (4, 16):
        report_path = Path(f"plans-{size}.html")
        plans_by_size[size] = plan_training(
            destination=f"plans-{size}.lm",
            global_batch=BatchConfig(limits={"max_examples": size}),
            plan_candidates=PlanCandidates(
                memory=[memory],
                recompute_fractions=[0, 0.5, 1],
                tail_save_counts=[0, 2],
            ),
            search=SearchOptions(workers=1),
            report=report_path,
        )
        (saved,) = load_plans(plans_by_size[size]).values()
        assert (
            saved.for_rank(0).program.bindings["parameter_summary"] == expected_summary
        )
        assert saved.settings["memory"] == memory.to_dict()
        assert saved.for_rank(0).timeline.makespan_ns > 0
        assert report_path.stat().st_size > 0
    losses = []
    with Server(
        service_root=tmp_path / "execute-service", authentication=auth
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token="t" * 32
        ) as service:
            for size, path in plans_by_size.items():
                plans = service.artifacts.upload(path).result(60)
                training = service.create_training_client(plans=plans).result(120)
                try:
                    plan_report = training.plans.report().result(60)
                    assert (
                        report_summary(
                            plan_report.download(f"traces/{size}/plans.html").result(60)
                        )
                        == expected_summary
                    )
                    config = training.get_config()
                    assert config.batches == (
                        BatchConfig(limits={"max_examples": size}),
                    )
                    assert config.memory == memory
                    algorithm = config.preparation.planning.search["algorithm"][
                        "options"
                    ]
                    assert algorithm["resolution_options"] == ("0", "1/2", "1")
                    assert algorithm["tail_save_counts"] == (0, 2)
                    assert (
                        config.preparation.planning.workers
                        == measured.config.preparation.planning.workers
                    )
                    batch = [
                        Datum(
                            {"value": np.arange(16, dtype=np.float32) / 16},
                            {
                                "targets": np.arange(8, dtype=np.float32) / 8,
                                "weights": 1 / (8 * size),
                            },
                        )
                    ] * size
                    result = training.step(
                        batch, optim={"lr": 1e-5}, runtime_trace=True
                    ).result(120)
                    assert result.completed_updates == 1 and math.isfinite(result.loss)
                    losses.append(result.loss)
                    report = (
                        result.traces[0]
                        .download_report(f"traces/{size}/runtime.html")
                        .result(60)
                    )
                    assert report_summary(report) == expected_summary
                    with pytest.raises(FileExistsError):
                        result.traces[0].download_report(report).result(60)
                finally:
                    training.close().result(60)
    assert losses[0] == pytest.approx(losses[1], rel=1e-5, abs=1e-5)
    assert launches == [("measure", "communicate")]
