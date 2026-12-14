"""Public Qwen4 training with host and file-backed embeddings."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from localmotion import build_training, load_plans, plan_training
from localmotion.checkpoint.archive import read_manifest
from localmotion.checkpoint.inspection import open_checkpoint
from localmotion.server import BearerTokens, Server
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    BuildCase,
    Memory,
    Model,
    Objective,
    Optimizer,
    PlanCandidates,
    ServiceClient,
    TrainingSetup,
    Weights,
)
from localmotion_client.preparation import BuildOptions, MeasurementConfig
from localmotion_client.text import text_batch


@pytest.mark.cuda
def test_scaled_fp8_file_lookup_preserves_provider_and_values(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    import mlops

    from localmotion import (
        CommunicationInfo,
        MemoryBudgets,
        apply_measurements,
        build_forward,
        measure_computation,
        plan_program,
    )

    class Lookup(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.empty(23, 128, device="meta", dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.register_buffer(
                "scale", torch.empty(1, device="meta", dtype=torch.bfloat16)
            )

        def forward(self, ids):
            return mlops.scaled_fp8_embedding(ids, self.weight, self.scale)

    program = build_forward(
        Lookup(),
        example_args=(torch.zeros(2, 4, dtype=torch.long),),
        mapped_parameters={"weight": "ssd"},
        ssd_cache_rows={"weight": 3},
    )
    operators = {
        op["operator"]
        for deps in program.bindings["operator_dependencies"].values()
        for op in deps
    }
    assert {"localmotion::file_embedding", "mlops::scaled_fp8_embedding"} <= operators
    measured = measure_computation(program, warmup_seconds=0.001, measure_seconds=0.002)
    plan = plan_program(
        apply_measurements(program, measured),
        memory_budgets=MemoryBudgets(2 << 30, 64 << 20),
        communication_info=CommunicationInfo(1e10, 1e10),
    )
    plan.save(tmp_path / "plan.lm")
    worker = Path(__file__).parent / "helpers/_file_embedding.py"
    subprocess.run(
        [
            sys.executable,
            *(["-S"] if sys.flags.no_site else []),
            str(worker),
            str(tmp_path),
        ],
        check=True,
        timeout=120,
    )


def exported_table_checksum(training, destination):
    weights = training.export_weights(weights="compute").result(120)
    root = weights.download(destination).result(60)
    with open_checkpoint(root / "ranks/rank-00000.lm") as stream:
        tensors = read_manifest(stream)["tensors"]
    return next(
        (
            row["blake3"]
            for row in tensors
            if row["name"].endswith(".ngram_embedding.weight")
        ),
        None,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "override,train_table,capacity,backing",
    [
        ("host", False, None, "host"),
        (None, False, None, "ssd"),
        ("ssd", False, None, "ssd"),
        (None, True, None, "host"),
        (None, True, 40, "host"),
    ],
    ids=["frozen-host-override", "frozen-ssd", "ssd-windowed", "dense", "row-sparse"],
)
def test_engram_public_training(tmp_path, override, train_table, capacity, backing):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    table = "*.ngram_embedding.weight"
    workload = TrainingSetup(
        model=Model(
            "qwen4moe",
            config={"preset": "tiny"},
            trainable=("*",) if train_table else None,
            initialize=Weights.random(seed=42),
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "float32",
                "opt_state_dtype": "float32",
                "master_dtype": "float32",
            },
        ),
        operations={"step": ["metrics"]},
    )
    builds = build_training(
        tmp_path / "builds.lm",
        workload,
        build_candidates=BuildCandidates(
            cases=[
                BuildCase(
                    8,
                    build=BuildOptions(
                        mapped_parameters={table: override} if override else None,
                        ssd_cache_rows={table: 5} if override == "ssd" else None,
                        sparse_gradient_rows=None
                        if capacity is None
                        else {table: capacity},
                    ),
                )
            ],
            microbatch_limits={"max_sequence_length": 8, "max_sequences": 2},
        ),
    )
    token = "qwen4-mapped-qualification" * 2
    with Server(
        service_root=tmp_path / "service", authentication=BearerTokens({token: "owner"})
    ) as server:
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token=token
        ) as service:
            measured = service.measure_training(
                builds,
                tmp_path / "measurements.lm",
                measurement=MeasurementConfig(
                    conditioning_seconds=0.001, measurement_seconds=0.003
                ),
            ).result(600)
            archive = plan_training(
                measured,
                tmp_path / "plans.lm",
                global_batch=BatchConfig(
                    limits={"token_capacity": 8, "max_sequences": 2}
                ),
                plan_candidates=PlanCandidates(
                    memory=[Memory(device_gib=5, spill_gib=1)]
                ),
            )
            saved = next(iter(load_plans(archive).values())).for_rank(0)
            mapped = {
                g.alias_group_id for g in saved.program.alias_groups if g.mapped_backing
            }
            grads = saved.program.bindings["mapped_gradients"]
            assert mapped and all(
                g.mapped_backing == backing
                for g in saved.program.alias_groups
                if g.alias_group_id in mapped
            )
            assert not any(
                getattr(action, "alias_group_id", None) in mapped
                for action in saved.schedule.actions
                if action.kind.value in {"fetch", "evict"}
            )
            if backing == "ssd":
                (bank,) = (
                    g for g in saved.program.alias_groups if g.alias_group_id in mapped
                )
                if override == "ssd":
                    assert bank.mapped_cache_bytes == 5 * (8 * 2 + 8)
                    assert not saved.program.bindings.get("mapped_prefetch")
                else:
                    assert bank.mapped_cache_bytes == 2 * 8 * 4 * (8 * 2 + 8)
                    assert set(saved.program.bindings["mapped_prefetch"]) == mapped
                assert bank.spill_size_bytes < bank.size_bytes
            assert len(grads) == int(train_table)
            if train_table:
                grad = next(
                    g
                    for g in saved.program.alias_groups
                    if g.alias_group_id == grads[0]
                )
                table_id = next(
                    r["object_id"]
                    for r in saved.program.bindings["registrations"]
                    if r["name"].endswith(".ngram_embedding.weight")
                )
                table_alias = next(
                    o.alias_group_id
                    for o in saved.program.objects
                    if o.object_id == table_id
                )
                bank = next(
                    g
                    for g in saved.program.alias_groups
                    if g.alias_group_id == table_alias
                )
                # The tiny BF16 table has eight features per row.
                expected = (
                    (2 * capacity + 1) * 9 * 4 if capacity else 2 * bank.size_bytes
                )
                assert grad.size_bytes == expected
            training = service.create_training_client(plans=archive).result(300)
            try:
                before = exported_table_checksum(training, tmp_path / "before")
                batch = text_batch([[8, 7, 9, 3, 7, 9, 2, 7, 9]])
                losses = []
                pending = [
                    training.step(
                        batch,
                        optim={"lr": 0.001, "weight_decay": 0.0},
                        runtime_trace=i == 1,
                    )
                    for i in range(2)
                ]
                for request in pending:
                    step = request.result(180)
                    losses.append(step.loss)
                assert (
                    all(math.isfinite(loss) for loss in losses)
                    and losses[1] < losses[0]
                )
                assert not step.artifact_issues
                report = tmp_path / "runtime.html"
                step.traces[0].download_report(report).result()
                if override is None and backing == "ssd":
                    payload = (
                        report.read_text()
                        .split('<script id="data" type="application/json">', 1)[1]
                        .split("</script>", 1)[0]
                    )
                    views = json.loads(payload)["views"]
                    assert [v["data"]["view"] for v in views] == ["traced", "simulated"]
                    for view in views:
                        data = view["data"]
                        replay = sum(
                            end - start
                            for task in data["compute"]
                            for start, end, kind in task[8]
                            if kind == "recompute"
                        )
                        assert replay > 0
                        assert data["summary"]["recompute_percent"] == pytest.approx(
                            100 * replay / data["summary"]["seconds"]
                        )
                after = exported_table_checksum(training, tmp_path / "after")
                assert (before != after) == train_table
            finally:
                training.close().result()
