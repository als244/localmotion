"""Replay measured and explicitly named schedules from one portable collection."""

import json
import zipfile

import pytest
import torch

from localmotion import build_training, load_plans, plan_training, write_memory_report
from localmotion.artifacts.collection import variant_collection
from localmotion.server import BearerTokens, Server
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Objective,
    Optimizer,
    PlanCandidates,
    PlanCase,
    ServiceClient,
    TrainingSetup,
    TransferRates,
)
from localmotion_client.parallelism import data_parallel
from localmotion_client.preparation import MeasurementConfig
from localmotion_client.text import text_batch
from workload_tests.components.test_moe_components import settings


@pytest.mark.cuda
def test_named_qwen_schedules_run_the_order_and_recomputation_in_the_plan(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    workload = TrainingSetup(
        model=settings("qwen3moe"),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw", precision={"gradient_dtype": "float32"}),
        operations={"step": ["metrics"]},
    )
    build = build_training(
        tmp_path / "builds.lm",
        workload,
        build_candidates=BuildCandidates(
            microbatch_sizes=[8],
            microbatch_limits={"max_sequence_length": 8, "max_sequences": 2},
            parallelism=[data_parallel(1), data_parallel(1, min_shard_bytes=0)],
        ),
    )
    measurement = tmp_path / "measurements.lm"
    token = "test-plan-variants" * 2
    with Server(
        service_root=tmp_path / "measurement-service",
        authentication=BearerTokens({token: "owner"}),
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token=token
        ) as service:
            service.measure_training(
                build,
                measurement,
                measurement=MeasurementConfig(
                    conditioning_seconds=0.001, measurement_seconds=0.003
                ),
            ).result(300)
    for path, phase in ((build, "build"), (measurement, "measure")):
        with zipfile.ZipFile(path) as archive:
            assert len(variant_collection(archive, phase).manifest["variants"]) == 2

    budget = Memory(device_gib=3, spill_gib=0.25)
    network = TransferRates("pcie", fetch_gib_per_second=12, evict_gib_per_second=10)
    global_batch = BatchConfig(limits={"token_capacity": 16, "max_sequences": 2})
    cases = PlanCandidates(
        cases=[
            PlanCase(
                base_name="observed",
                memory=budget,
                recompute_fractions=[0, 1],
                data_orderings=[(1, 2), (2, 1)],
            ),
            PlanCase(
                base_name="custom",
                memory=budget,
                optimizer_ordering="tail",
                communication=network,
                recompute_fractions=[0, 1],
                data_orderings=[(1, 2), (2, 1)],
            ),
        ]
    )
    archive = plan_training(
        measurement,
        tmp_path / "plans.lm",
        global_batch=global_batch,
        plan_candidates=cases,
        workers=2,
        save_alternatives=True,
        report=tmp_path / "plans.html",
    )
    plans = load_plans(archive)
    assert {name for name, plan in plans.items() if not plan.alternative} == {
        "observed",
        "custom",
    }
    alternatives = [plan for plan in plans.values() if plan.name.startswith("custom--")]
    assert {plan.settings["data_ordering"]["depth"] for plan in alternatives} == {1, 2}
    assert len({tuple(plan.for_rank(0).selections) for plan in alternatives}) > 1
    winner = plans["observed"]
    assert winner.settings["optimizer_ordering"] == "stage_interleaved"
    assert plans["custom"].settings["optimizer_ordering"] == "tail"
    other = next(
        plan
        for plan in alternatives
        if plan.settings["data_ordering"]["depth"]
        != winner.settings["data_ordering"]["depth"]
        and plan.for_rank(0).selections != winner.for_rank(0).selections
    )
    assert other.name in (tmp_path / "plans.html").read_text()

    swept = tmp_path / "sweep.lm"
    report = write_memory_report(
        measurement,
        tmp_path / "memory.html",
        global_batch=global_batch,
        device_gib=budget.device_gib,
        spill_gib=budget.spill_gib,
        communication=network,
        plans=swept,
    )
    html = report.path.read_text()
    assert "minimum shard 0 B" in html and "minimum shard 2 MiB" in html
    assert "Timing assumptions · pcie" in html
    assert "__TIMING_" not in html
    selected = report.plans[budget.device_gib]
    assert selected.settings["communication"]["name"] == network.name
    assert selected.for_rank(0).communication_info.fetch_bytes_per_second == 12 << 30

    batch = text_batch([list(range(9)), list(range(9, 18))])
    losses = []
    with Server(
        service_root=tmp_path / "execute-service",
        authentication=BearerTokens({token: "owner"}),
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token=token
        ) as service:
            for path, name, saved in (
                (archive, None, winner),
                (archive, other.name, other),
                (swept, selected.name, selected),
            ):
                training = service.create_training_client(
                    plans=path, plan_name=name
                ).result(180)
                try:
                    step = training.step(
                        batch, optim={"lr": 0.001}, runtime_trace=True
                    ).result(120)
                    losses.append(step.loss)
                    trace = tmp_path / f"{saved.name}.lm"
                    step.traces[0].download(trace).result()
                    with zipfile.ZipFile(trace) as handle:
                        assert (
                            json.loads(handle.read("manifest.json"))["operation"]
                            == "step"
                        )
                        measured = json.loads(handle.read("step.json"))["tasks"]
                    plan = saved.for_rank(0)
                    tasks = plan._costed_program.selected_tasks(plan.selections)
                    actual = sorted(
                        measured.values(), key=lambda task: task["execution_ordinal"]
                    )
                    assert [task.task_id for task in tasks] == [
                        task["task_id"] for task in actual
                    ]
                finally:
                    training.close().result()
    for loss in losses[1:]:
        assert losses[0] == pytest.approx(loss, rel=2e-5, abs=2e-5)
