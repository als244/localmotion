"""Exercise the public demo entry points and the Qwen build declarations."""

import json
import runpy
import subprocess
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, Mock

import pytest

from localmotion import parameter_summary
from localmotion.parallelism import Parallelism
from localmotion.training.components import load_registry
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import BatchConfig, LoRA, Memory, Model, Objective, Optimizer
from localmotion_client.parallelism import data_parallel
from localmotion_client.preparation import PlanningOptions
from localmotion_client.text import text_build_candidates
from workload_tests.initialization.test_local_pretrained import checkpoint


def test_qwen35_9b_examples_share_workload_across_budgets(monkeypatch, tmp_path):
    from examples.client import qwen35_9b_full, qwen35_9b_full_14gib

    class RequestReceived(Exception):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["demo", "--url", "http://127.0.0.1:8000"])
    service = MagicMock()
    monkeypatch.setattr(qwen35_9b_full, "ServiceClient", service)
    create = service.return_value.create_training_client
    create.side_effect = RequestReceived
    for demo in (qwen35_9b_full, qwen35_9b_full_14gib):
        with pytest.raises(RequestReceived):
            demo.main()
        assert (tmp_path / "runs/client" / demo.__name__.split(".")[-1]).is_dir()

    regular, smaller = (call.kwargs for call in create.call_args_list)
    assert regular["model"] == Model.from_pretrained("Qwen/Qwen3.5-9B")
    assert regular["global_batch"] == BatchConfig(
        limits={
            "token_capacity": 65536,
            "max_sequence_length": 8192,
            "max_sequences": 64,
        }
    )
    assert regular["memory"] == Memory(24, 128)
    assert smaller == {**regular, "memory": Memory(14, 128)}
    for budget in (12, 75):
        monkeypatch.setattr(sys, "argv", ["demo", "--device-gib", str(budget)])
        with pytest.raises(RequestReceived):
            qwen35_9b_full.main()
        assert create.call_args.kwargs == {**regular, "memory": Memory(budget, 128)}


@pytest.mark.parametrize(
    "example,default,budget",
    [
        ("qwen35_35b_lora", 12, 6),
        ("qwen35_35b_lora", 12, 8),
        ("qwen35_35b_lora", 12, 24),
        ("qwen35_35b_lora", 12, 75),
        ("qwen35_35b_128k", 28, 31),
        ("qwen35_35b_128k", 28, 75),
    ],
)
def test_qwen35_moe_device_budget_preserves_workload(
    monkeypatch, tmp_path, example, default, budget
):
    class RequestReceived(Exception):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("examples.data.text.TokenBatches", Mock())
    service = Mock()
    monkeypatch.setattr("localmotion_client.ServiceClient", service)
    create = service.return_value.create_training_client
    create.side_effect = RequestReceived
    for flags in ([], ["--device-gib", str(budget)]):
        monkeypatch.setattr(sys, "argv", ["demo", *flags])
        with pytest.raises(RequestReceived):
            runpy.run_module(f"examples.client.{example}", run_name="__main__")
    regular, override = (call.kwargs for call in create.call_args_list)
    assert regular["memory"] == Memory(default, 128)
    assert override == {**regular, "memory": Memory(budget, 128)}


def test_qwen35_397b_full_finetune(monkeypatch, tmp_path):
    from examples.pipeline.qwen35_397b import settings
    from localmotion.parallelism.resolve import ParameterGeometry, resolve_parameters

    monkeypatch.setenv("QWEN_CHECKPOINT", str(tmp_path))
    setup = settings.workload()
    assert setup.model == Model.from_pretrained(str(tmp_path.resolve()))
    assert setup.objective == Objective("cross_entropy")
    assert setup.optimizer.precision == {
        "gradient_dtype": "bfloat16",
        "master_dtype": "bfloat16",
        "opt_state_dtype": "bfloat16",
        "parameter_rounding": "stochastic",
        "opt_state_rounding": "stochastic",
    }
    assert settings.TOKENS == 2_097_152
    assert (settings.DEVICE_GIB, settings.SPILL_GIB) == (75, 112)
    (dp, flat), (ep, grouped) = settings.candidates().by_layout()
    assert flat == grouped
    assert flat.microbatch_limits == {"max_sequence_length": 8192, "max_sequences": 8}
    assert [c.microbatch_size for c in flat.cases] == [8192, 16384, 32768, 65536]
    assert all(
        c.build.to_dict()["graph_pair_policy"]["config"]["name"] == "cost-input"
        for c in flat.cases
    )
    world = (tuple(range(32)),)
    copies = tuple(tuple(range(i, 32, 8)) for i in range(8))
    for layout, experts, owners in [(dp, 512, world), (ep, 64, copies)]:
        up, down, norm = resolve_parameters(
            layout,
            (
                ParameterGeometry(
                    ("blocks.0.moe.experts.gate_up_weight",),
                    (experts, 2048, 4096),
                    True,
                ),
                ParameterGeometry(
                    ("blocks.0.moe.experts.down_weight",), (experts, 4096, 1024), True
                ),
                ParameterGeometry(("blocks.0.attn_norm.weight",), (4096,), True),
            ),
        )
        for param in (up, down):
            assert param.global_shape[0] == 512
            assert param.compute_weights == param.gradients == param.optimizer
            assert param.compute_weights.groups == owners
        assert norm.compute_weights == norm.gradients == norm.optimizer
        assert norm.optimizer.groups == world


def test_qwen38_fp8_lora(monkeypatch, tmp_path):
    from examples.pipeline.qwen38_2p4t import settings
    from localmotion.parallelism.resolve import ParameterGeometry, resolve_parameters

    monkeypatch.setenv("QWEN_CHECKPOINT", str(tmp_path))
    setup = settings.workload()
    assert setup.model == Model.from_pretrained(
        str(tmp_path.resolve()), lora=LoRA(rank=32, alpha=32)
    )
    assert setup.objective == Objective("cross_entropy")
    assert setup.optimizer == Optimizer(
        "adamw",
        precision=dict.fromkeys(
            ("gradient_dtype", "master_dtype", "opt_state_dtype"), "float32"
        ),
    )
    (dp, flat), (ep, grouped) = settings.candidates().by_layout()
    assert flat == grouped
    assert flat.microbatch_limits == {"max_sequence_length": 32768, "max_sequences": 1}
    (case,) = flat.cases
    assert case.microbatch_size == 32768
    assert case.build.to_dict()["graph_pair_policy"]["config"]["name"] == "cost-input"
    assert settings.TOKENS == 1_048_576
    world = (tuple(range(32)),)
    copies = tuple(tuple(range(i, 32, 8)) for i in range(8))
    for layout, count, owners in [(dp, 512, world), (ep, 64, copies)]:
        shapes = {
            "gate_up_weight": (count, 4096, 8192),
            "down_weight": (count, 8192, 2048),
            "lora_gate_up_b": (count, 4096, 32),
            "lora_down_a": (count, 32, 2048),
            "lora_gate_up_a": (1, 64, 8192),
            "lora_down_b": (1, 8192, 32),
        }
        geometry = tuple(
            ParameterGeometry(
                (f"blocks.0.moe.experts.{name}",), shape, name.startswith("lora_")
            )
            for name, shape in shapes.items()
        )
        for param, item in zip(
            resolve_parameters(layout, geometry), geometry, strict=True
        ):
            shared = item.shape[0] == 1
            assert param.global_shape[0] == (1 if shared else 512)
            assert param.compute_weights.groups == (world if shared else owners)
            if item.trainable:
                assert param.gradients == param.optimizer == param.compute_weights


def test_qwen36_cp8_full_finetune(monkeypatch, tmp_path):
    from localmotion_client.parallelism import context_parallel

    monkeypatch.setenv("QWEN_CHECKPOINT", str(tmp_path))
    monkeypatch.setenv("QWEN_VARIANT", "cp8-1m")
    monkeypatch.delenv("LOCALMOTION_OUTPUT", raising=False)
    module = "examples.pipeline.qwen36_35b.settings"
    monkeypatch.delitem(sys.modules, module, raising=False)
    recipe = runpy.run_module(module)
    setup = recipe["workload"]()
    assert recipe["OUTPUT"] == Path("runs/qwen36-35b-cp8-1m")
    assert recipe["SEQUENCE_LENGTH"] == recipe["TOKENS"] == 1_048_576
    assert (recipe["DEVICE_GIB"], recipe["SPILL_GIB"]) == (75, 112)
    assert setup.model.lora is None and setup.model.trainable is None
    assert setup.model.config["architecture"] == {"max_seq_len": 1_048_576}
    ((layout, candidates),) = recipe["candidates"]().by_layout()
    assert layout == context_parallel(data_parallel(8), size=8)
    assert candidates.microbatch_limits == {
        "max_sequence_length": 1_048_576,
        "max_sequences": 1,
    }
    (case,) = candidates.cases
    assert case.microbatch_size == 1_048_576 and case.max_datums == 1
    assert (
        case.build.to_dict()["graph_pair_policy"]["config"]["name"] == "cost-attention"
    )


def test_qwen36_full_finetune(monkeypatch, tmp_path):
    from examples.pipeline.qwen36_35b import settings
    from localmotion.parallelism.resolve import ParameterGeometry, resolve_parameters

    monkeypatch.setenv("QWEN_CHECKPOINT", str(tmp_path))
    setup = settings.workload()
    assert setup.model == Model.from_pretrained(str(tmp_path.resolve()))
    assert setup.objective == Objective("cross_entropy")
    assert setup.optimizer == Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "bfloat16",
            "master_dtype": "bfloat16",
            "opt_state_dtype": "bfloat16",
            "parameter_rounding": "stochastic",
            "opt_state_rounding": "stochastic",
        },
    )
    assert settings.SEQUENCE_LENGTH == 131_072
    assert settings.TOKENS == 1_048_576
    (dp, flat), (ep, grouped) = settings.candidates().by_layout()
    assert flat == grouped
    assert flat.microbatch_limits == {"max_sequence_length": 131072, "max_sequences": 1}
    assert [
        c.build.to_dict()["graph_pair_policy"]["config"]["name"] for c in flat.cases
    ] == [
        "cost-input",
        "cost-attention",
    ]
    for case in flat.cases:
        assert case.microbatch_size == settings.SEQUENCE_LENGTH
        assert case.build.to_dict()["chunking"] is None
    for layout, local_count in ((dp, 256), (ep, 32)):
        banks = (
            ParameterGeometry(
                ("blocks.0.moe.experts.gate_up_weight",),
                (local_count, 1024, 2048),
                True,
                storage_bytes=local_count * 1024 * 2048 * 2,
            ),
            ParameterGeometry(
                ("blocks.0.moe.experts.down_weight",),
                (local_count, 2048, 512),
                True,
                storage_bytes=local_count * 2048 * 512 * 2,
            ),
        )
        for bank in resolve_parameters(layout, banks):
            assert bank.global_shape[0] == 256
            assert bank.optimizer == bank.gradients == bank.compute_weights


@pytest.mark.parametrize(
    "example,count", [("qwen35_397b", 4), ("qwen38_2p4t", 4), ("qwen36_35b", 1)]
)
def test_qwen_moe_places_each_ep_group_on_one_node(example, count):
    measure = import_module(f"examples.pipeline.{example}.measure").measure

    service = Mock()
    nodes = [f"node-{i}" for i in range(count)]
    measure(service, nodes)
    workers = service.measure_training.call_args.kwargs["worker_resources"]
    assert [(w.node, list(w.devices)) for w in workers] == [
        (node, [index]) for node in nodes for index in range(8)
    ]
    with pytest.raises(ValueError, match=r"distinct|one service node"):
        measure(service, ["first"] * 4)


@pytest.mark.parametrize(
    "example,budget,tokens,use_default",
    [
        ("qwen35_397b", 32, 2_097_152, False),
        ("qwen35_397b", 64, 2_097_152, False),
        ("qwen38_2p4t", 75, 1_048_576, True),
        ("qwen36_35b", 40, 1_048_576, True),
        ("qwen36_35b", 75, 1_048_576, False),
    ],
)
def test_qwen_moe_plan_budgets(
    monkeypatch, tmp_path, example, budget, tokens, use_default
):
    settings = import_module(f"examples.pipeline.{example}.settings")
    plan = Mock()
    monkeypatch.setattr("localmotion.plan_training", plan)
    target = tmp_path / str(budget)
    argv = ["plan", "--output", str(target)]
    if not use_default:
        argv.extend(["--device-gib", str(budget)])
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_module(f"examples.pipeline.{example}.plan", run_name="__main__")
    args, options = plan.call_args
    assert args == (settings.OUTPUT / "measurements.lm", target / "plans.lm")
    assert options["report"] == target / "plans.html"
    assert list(options["plan_candidates"].memory) == [Memory(budget, 112)]
    assert options["global_batch"] == BatchConfig(limits={"token_capacity": tokens})


def test_qwen38_memory_sweep_shares_plan_search(monkeypatch, tmp_path):
    from examples.pipeline.qwen38_2p4t import settings

    monkeypatch.setattr(settings, "OUTPUT", tmp_path)
    plan, sweep = Mock(), Mock()
    monkeypatch.setattr("localmotion.plan_training", plan)
    monkeypatch.setattr("localmotion.write_memory_report", sweep)
    monkeypatch.setattr(sys, "argv", ["plan"])
    runpy.run_module("examples.pipeline.qwen38_2p4t.plan", run_name="__main__")
    runpy.run_module("examples.pipeline.qwen38_2p4t.memory", run_name="__main__")
    opts = sweep.call_args.kwargs
    assert opts["reference_plan"] == plan.call_args.args[1]
    assert opts["search"].to_dict() == plan.call_args.kwargs["search"].to_dict()
    assert (
        "tight-transfer"
        in opts["search"].resolved_algorithm.options.residency_strategies
    )
    assert opts["global_batch"] == plan.call_args.kwargs["global_batch"]
    assert opts["spill_gib"] == 112 and 75 in opts["device_gib"]


@pytest.mark.parametrize(
    "profile,selection",
    [
        (False, {}),
        (True, {}),
        (True, {"profile_ranks": "all"}),
        (True, {"profile_ranks": [3, 7]}),
        (True, {"profile_nodes": ["node-0"]}),
    ],
)
@pytest.mark.parametrize(
    "example,length,sequences,ranks",
    [
        ("qwen35_397b", 8192, 256, 32),
        ("qwen38_2p4t", 32768, 32, 32),
        ("qwen36_35b", 131072, 8, 8),
    ],
)
def test_qwen_moe_trace_and_capture(
    monkeypatch, tmp_path, profile, selection, example, length, sequences, ranks
):
    from examples.pipeline._qwen_moe import worker_resources

    execute = import_module(f"examples.pipeline.{example}.execute")
    batches = Mock(return_value=list(range(13)))
    monkeypatch.setattr("examples.pipeline._qwen_execute.TokenBatches", batches)
    nodes = [f"node-{i}" for i in range(ranks // 8)]
    service = Mock()
    training = service.create_training_client.return_value.result.return_value
    training.get_config.return_value.to_dict.return_value = {}
    traces = [Mock() for _ in range(ranks)]
    results = []
    for step in range(1, 14):
        result = Mock(
            completed_updates=step, loss=2.0, execution_seconds=22.0, artifact_issues=[]
        )
        result.record.to_dict.return_value = {"step": step}
        result.traces = traces if step == 11 else []
        results.append(Mock(result=Mock(return_value=result)))
    training.step.side_effect = results
    capture = training.profiler_capture.return_value.result.return_value
    capture.record.status = "ready"
    capture.record.to_dict.return_value = {}
    output = tmp_path / "execution"
    execute.train(
        service,
        nodes=nodes,
        plans=tmp_path / "plans.lm",
        data=tmp_path,
        output=output,
        profile=profile,
        **selection,
    )
    batches.assert_called_once_with(tmp_path, length, sequences)
    options = service.create_training_client.call_args.kwargs
    assert options["worker_resources"] == worker_resources(nodes, node_count=ranks // 8)
    profiler = options["execution"].profiler
    captured = tuple(range(0, ranks, 8))
    if selection.get("profile_ranks") == "all":
        captured = tuple(range(ranks))
    elif "profile_ranks" in selection:
        captured = (3, 7)
    elif "profile_nodes" in selection:
        captured = tuple(range(8))
    expected = {"start_step": 12, "num_steps": 2, "ranks": captured}
    assert profiler == (expected if profile else None)
    count = 13 if profile else 11
    calls = training.step.call_args_list
    assert [c.args[0] for c in calls] == list(range(count))
    assert [c.args[0] for c in calls if c.kwargs["runtime_trace"]] == [10]
    assert json.loads((output / "results.json").read_text())[-1] == {"step": count}
    training.close.assert_called_once()
    traces[0].download_report.assert_called_once_with(output / "runtime.html")
    traces[-1].download.assert_called_once_with(output / f"raw/rank-{ranks - 1}.zip")
    requested = tuple(
        c.kwargs["rank"] for c in training.profiler_capture.call_args_list
    )
    assert requested == (captured if profile else ())


@pytest.mark.parametrize(
    "args, ranks, nodes",
    [
        ([], None, None),
        (["--profile-ranks", "all"], "all", None),
        (["--profile-ranks", "7", "16"], [7, 16], None),
        (["--profile-nodes", "d"], None, ["d"]),
    ],
)
def test_qwen_capture_cli(monkeypatch, tmp_path, args, ranks, nodes):
    from examples.pipeline import _qwen_execute

    monkeypatch.setattr(_qwen_execute, "ServiceClient", MagicMock())
    monkeypatch.setattr(
        sys, "argv", ["execute", "--nodes", "a", "b", "c", "d", "--profile", *args]
    )
    train = Mock()
    _qwen_execute.execute_cli(train, tmp_path, "test")
    options = train.call_args.kwargs
    assert options["profile"] is True
    assert options["profile_ranks"] == ranks
    assert options["profile_nodes"] == nodes


@pytest.mark.parametrize(
    "args",
    [
        ["--profile-ranks", "all"],
        ["--profile", "--profile-ranks", "all", "1"],
        ["--profile", "--profile-ranks", "0", "--profile-nodes", "a"],
    ],
)
def test_qwen_capture_cli_rejects_invalid_selection(monkeypatch, tmp_path, args):
    from examples.pipeline import _qwen_execute

    monkeypatch.setattr(sys, "argv", ["execute", "--nodes", "a", "b", "c", "d", *args])
    service = MagicMock()
    monkeypatch.setattr(_qwen_execute, "ServiceClient", service)
    with pytest.raises(SystemExit) as error:
        _qwen_execute.execute_cli(Mock(), tmp_path, "test")
    assert error.value.code == 2
    service.assert_not_called()


def test_qwen_moe_runtime_trace_survives_a_later_profile_failure(monkeypatch, tmp_path):
    from examples.pipeline.qwen38_2p4t import execute

    monkeypatch.setattr(
        "examples.pipeline._qwen_execute.TokenBatches", lambda *_: range(4)
    )
    service = Mock()
    training = service.create_training_client.return_value.result.return_value
    training.get_config.return_value.to_dict.return_value = {}
    traces = [Mock() for _ in range(32)]
    updates = []
    for step in (1, 2, 3):
        result = Mock(
            completed_updates=step, execution_seconds=1.0, loss=2.0, artifact_issues=[]
        )
        result.record.to_dict.return_value = {"step": step}
        result.traces = traces if step == 2 else []
        updates.append(Mock(result=Mock(return_value=result)))
    updates.append(Mock(result=Mock(side_effect=RuntimeError("profile failed"))))
    training.step.side_effect = updates
    output = tmp_path / "execution"
    with pytest.raises(RuntimeError, match="profile failed"):
        execute.train(
            service,
            nodes=[f"node-{i}" for i in range(4)],
            plans=tmp_path / "plans.lm",
            data=tmp_path,
            output=output,
            ordinary_steps=1,
            profile=True,
        )
    training.close.assert_called_once()
    traces[0].download_report.assert_called_once_with(output / "runtime.html")
    traces[31].download.assert_called_once_with(output / "raw/rank-31.zip")
    assert json.loads((output / "results.json").read_text())[-1] == {"step": 3}


@pytest.mark.parametrize(
    "args,budget",
    [([], 24), (["--device-gib", "20"], 20), (["--device-gib", "10"], 10)],
)
def test_qwen_pipeline_budget(monkeypatch, args, budget):
    plan = Mock()
    monkeypatch.setattr("localmotion.plan_training", plan)
    monkeypatch.setattr(sys, "argv", ["plan", *args])
    runpy.run_module("examples.pipeline.qwen30b.plan", run_name="__main__")
    request = plan.call_args.kwargs
    assert list(request["plan_candidates"].memory) == [Memory(budget, 96)]
    assert request["global_batch"] == BatchConfig(limits={"token_capacity": 2097152})


@pytest.mark.parametrize("build_only", [False, True])
def test_qwen_dp8_demo_requests_eight_ranks_in_both_modes(
    monkeypatch, tmp_path, build_only
):
    from examples.pipeline.qwen30b.settings import workload

    class RequestReceived(Exception):
        pass

    build = Mock(side_effect=RequestReceived)
    service = Mock()
    service.return_value.create_training_client.side_effect = RequestReceived
    monkeypatch.setattr("localmotion.build_training", build)
    monkeypatch.setattr("localmotion_client.ServiceClient", service)
    monkeypatch.setattr("examples.data.text.TokenBatches", Mock())
    target = tmp_path / "builds.lm"
    args = ["demo", "--output", str(tmp_path), "--url", "http://127.0.0.1:8000"]
    if build_only:
        args += ["--build-only", str(target)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(RequestReceived):
        runpy.run_module("examples.client.qwen3_30b_dp8", run_name="__main__")

    if build_only:
        service.assert_not_called()
        path, config = build.call_args.args
        assert path == target
        candidates = build.call_args.kwargs["build_candidates"]
        planning = {}
    else:
        build.assert_not_called()
        options = service.return_value.create_training_client.call_args.kwargs
        config, candidates = options["config"], options["build_candidates"]
        planning = {"global_batch": options["global_batch"]}
        assert options["global_batch"] == BatchConfig(
            limits={"token_capacity": 2097152}
        )
    assert config == replace(workload, memory=Memory(24, 96))
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        config,
        build_candidates=candidates,
        **planning,
    )
    if build_only:
        assert setup.config.batches == ()
    else:
        assert setup.config.batches[0].limits["token_capacity"] == 2097152
    layout = setup.context.parallelism
    assert replace(layout, inputs=None) == Parallelism.dp(ranks_per_replica=8)
    assert layout.inputs.partitions.groups == tuple((rank,) for rank in range(8))
    assert {case.microbatch_size for case in setup.config.preparation.cases} == {
        8192,
        16384,
        32768,
        65536,
    }


def test_client_examples_import_without_the_engine_or_frameworks():
    code = """
import importlib.abc, sys
forbidden = {"localmotion", "mlops", "torch", "triton", "localmotion_workloads"}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name.split('.')[0] in forbidden:
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from examples.advanced.checkpoint_resume import resume_training
from examples.client import qwen35_9b_full, qwen35_9b_full_14gib
from examples.data.text import ConversationBatches, DocumentBatches, TokenBatches
from examples.pipeline.qwen30b.build import candidates
from examples.pipeline.qwen30b.settings import workload
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=Path(__file__).resolve().parents[3],
    )


@pytest.mark.parametrize("family", ["qwen3moe", "qwen35moe"])
def test_chunk_and_retention_choices_resolve_with_checkpoint_router_weight(
    tmp_path, family
):
    checkpoint(tmp_path, family)
    path = tmp_path / "config.json"
    metadata = json.loads(path.read_text())
    metadata.get("text_config", metadata)["router_aux_loss_coef"] = 0.25
    path.write_text(json.dumps(metadata))
    lora = family == "qwen35moe"
    model = Model.from_pretrained(
        str(tmp_path),
        config={
            "architecture": {"max_seq_len": 4},
            **({"lora_seed": 45} if lora else {}),
        },
        lora=LoRA(32) if lora else None,
    )
    registry = load_registry(["localmotion-workloads"])
    terms = {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")}
    request = dict(
        model=model,
        objective=Objective.sum(terms),
        optimizer=Optimizer("adamw"),
        memory=Memory(4, 1),
        global_batch=BatchConfig(
            limits={"token_capacity": 16, "max_sequence_length": 4, "max_sequences": 4}
        ),
        build_candidates=text_build_candidates(
            microbatch_tokens=[4, 8],
            projection_chunks=[2],
            moe_chunks=[2, 4],
            retention=["cost-input", "cost-attention"],
            parallelism=[data_parallel(2)],
        ),
        planning=PlanningOptions(
            microbatch_counts=[1, 2],
            recompute_fractions=["0", "1/2", "1"],
            tail_save_counts=[0, 2],
        ),
    )
    pinned = resolve_training(registry, **request).config.model
    assert pinned.initialize.revision.startswith("local-metadata:")
    assert pinned.config["lora_seed"] == (45 if lora else None)
    request.update(
        model=pinned,
        objective=Objective.sum(
            terms,
            weights={"balance": pinned.config["architecture"]["router_aux_loss_coef"]},
        ),
    )
    setup = resolve_training(registry, **request)
    assert setup.config.objective.defaults["balance.weight"] == 0.25
    assert len(setup.config.preparation.cases) == 8
    for case in setup.config.preparation.cases:
        assert (
            case.build.to_dict()["chunking"]["config"]["token_capacity"]
            == case.microbatch_size
        )
    for rows in prepare_layouts(setup).families.values():
        for row in rows:
            assert (
                sum(
                    buffer.fields["inputs", "tokens"][0]
                    for buffer in row.candidate.schedule.buffers
                )
                <= 16
            )


@pytest.mark.parametrize(
    "variant,length,device,spill,output",
    [
        ("lora-64k", 65_536, 24, 112, "runs/qwen4"),
        ("lora-200k", 204_800, 75, 200, "runs/qwen4-lora-200k"),
        ("lora-256k", 262_144, 75, 256, "runs/qwen4-lora-256k"),
    ],
)
def test_qwen4_lora_variant(monkeypatch, variant, length, device, spill, output):
    monkeypatch.setenv("QWEN_VARIANT", variant)
    monkeypatch.delenv("LOCALMOTION_OUTPUT", raising=False)
    recipe = runpy.run_module("examples.pipeline.qwen4.settings")
    assert recipe["workload"]().model.lora == LoRA(rank=32, alpha=32)
    assert recipe["SEQUENCE_LENGTH"] == length
    assert (recipe["DEVICE_GIB"], recipe["SPILL_GIB"]) == (device, spill)
    assert recipe["OUTPUT"] == Path(output)


@pytest.mark.parametrize(
    "variant", ["lora-64k", "last-two-64k", "last-two-128k", "lora-200k", "lora-256k"]
)
def test_qwen4_build_defaults_and_explicit_search(monkeypatch, variant):
    monkeypatch.setenv("QWEN_VARIANT", variant)
    settings = ModuleType("examples.pipeline.qwen4.settings")
    settings.__dict__.update(runpy.run_module(settings.__name__))
    monkeypatch.setitem(sys.modules, settings.__name__, settings)
    build = runpy.run_module("examples.pipeline.qwen4.build")
    length = build["SEQUENCE_LENGTH"]

    def chunks(case):
        policy = case.build.to_dict()["chunking"]
        if policy is None:
            return length, length
        config = policy["config"]
        return config["chunk_size"], config["expert_chunk_size"]

    def choice(case):
        policy = case.build.to_dict()["graph_pair_policy"]
        return chunks(case), policy["config"]["name"]

    policies = ("attention-input", "cost-input", "cost-attention")
    assert [choice(case) for case in build["candidates"]().cases] == [
        ((projection, 32_768), policy)
        for projection in (length, 8192)
        for policy in ("cost-input", "cost-attention")
    ]

    candidates = build["candidates"](
        projection_chunks=[0, 8192], moe_chunks=[0, 8192, 32_768], retention=policies
    )
    assert [choice(case) for case in candidates.cases] == [
        ((projection, expert), policy)
        for projection in (length, 8192)
        for expert in (length, 8192, 32_768)
        for policy in policies
    ]
    assert candidates.microbatch_limits == {
        "max_sequence_length": length,
        "max_sequences": 1,
    }
    custom = build["candidates"](
        projection_chunks=[0], moe_chunks=[8192], retention=["cost-input"]
    )
    assert [choice(case) for case in custom.cases] == [((length, 8192), "cost-input")]


@pytest.mark.parametrize(
    "variant,length,device,tokens",
    [
        ("decoder-8k", 8192, 24, 2_097_152),
        ("decoder-128k", 131_072, 24, 1_048_576),
        ("cp8-1m", 1_048_576, 75, 1_048_576),
    ],
)
def test_qwen4_decoder_training(monkeypatch, tmp_path, variant, length, device, tokens):
    from localmotion_client.parallelism import context_parallel, expert_parallel

    monkeypatch.setenv("QWEN_VARIANT", variant)
    monkeypatch.setenv("QWEN_CHECKPOINT", str(tmp_path))
    monkeypatch.delenv("LOCALMOTION_OUTPUT", raising=False)
    settings = ModuleType("examples.pipeline.qwen4.settings")
    recipe = runpy.run_module(settings.__name__)
    settings.__dict__.update(recipe)
    monkeypatch.setitem(sys.modules, settings.__name__, settings)
    build = runpy.run_module("examples.pipeline.qwen4.build")
    assert recipe["OUTPUT"] == Path(f"runs/qwen4-{variant}")
    assert (recipe["DEVICE_GIB"], recipe["SPILL_GIB"]) == (device, 112)
    setup = recipe["workload"]()
    execute = runpy.run_module("examples.pipeline.qwen4.execute")
    assert execute["train"].keywords["execution"] == setup.execution
    assert execute["train"].keywords["tokens"] == tokens
    assert execute["train"].keywords["sequence_length"] == length
    assert setup.model.lora is None
    assert setup.optimizer == Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "bfloat16",
            "master_dtype": "bfloat16",
            "opt_state_dtype": "bfloat16",
            "parameter_rounding": "stochastic",
            "opt_state_rounding": "stochastic",
        },
    )
    model = replace(
        setup.model, name="qwen4moe", config={"preset": "35b-a3b"}, initialize=None
    )
    summary = parameter_summary(replace(setup, model=model))
    assert summary.trainable_parameters == 35_024_497_280
    assert sum(p.trainable for p in summary.parameters) == 841
    for p in summary.parameters:
        frozen = ".indexer." in p.name or p.name.endswith(".ngram_embedding.weight")
        assert p.trainable == (not frozen)
    if variant == "decoder-8k":
        max_sequences = 8
        experts = [
            "blocks.*.moe.experts.gate_up_weight",
            "blocks.*.moe.experts.down_weight",
        ]
        layouts = [
            (data_parallel(8), [16_384, 32_768]),
            (
                expert_parallel(8, experts=experts, ranks_per_expert_group=8),
                [8192, 16_384],
            ),
        ]
    else:
        max_sequences = 1
        widths = (1, 2, 4, 8) if variant == "decoder-128k" else (8,)
        layouts = [
            (context_parallel(data_parallel(8), size=w), [length]) for w in widths
        ]
    for (layout, candidates), (expected, sizes) in zip(
        build["candidates"]().by_layout(), layouts, strict=True
    ):
        assert layout == expected
        assert candidates.microbatch_limits == {
            "max_sequence_length": length,
            "max_sequences": max_sequences,
        }
        assert [case.microbatch_size for case in candidates.cases] == sizes
        for case in candidates.cases:
            assert case.max_datums == max_sequences
            opts = case.build.to_dict()
            assert opts["chunking"] is None
            assert opts["graph_pair_policy"]["config"]["name"] == "cost-attention"

    plan = Mock()
    monkeypatch.setattr("localmotion.plan_training", plan)
    monkeypatch.setattr(
        sys, "argv", ["plan", "--device-gib", "75", "--output", str(tmp_path)]
    )
    runpy.run_module("examples.pipeline.qwen4.plan", run_name="__main__")
    args, kwargs = plan.call_args
    assert args == (recipe["OUTPUT"] / "measurements.lm", tmp_path / "plans.lm")
    assert kwargs["report"] == tmp_path / "plans.html"
    assert kwargs["report_alternatives"] == (
        ["data_ordering"] if variant == "decoder-128k" else []
    )
    assert kwargs["workers"] == (1 if variant == "decoder-8k" else 8)
    assert kwargs["global_batch"].limits == {
        "token_capacity": tokens,
        "max_sequence_length": length,
        "max_sequences": tokens // length,
    }


@pytest.mark.parametrize(
    "variant,length", [("last-two-64k", 65536), ("last-two-128k", 131072)]
)
def test_qwen4_last_two_variant_freezes_routers_and_sparse_indexers(
    monkeypatch, variant, length
):
    monkeypatch.setenv("QWEN_VARIANT", variant)
    monkeypatch.delenv("LOCALMOTION_OUTPUT", raising=False)
    recipe = runpy.run_module("examples.pipeline.qwen4.settings")
    assert recipe["SEQUENCE_LENGTH"] == length
    assert (recipe["DEVICE_GIB"], recipe["SPILL_GIB"]) == (24, 112)
    assert recipe["OUTPUT"] == Path(f"runs/qwen4-{variant}")
    workload = recipe["workload"]()
    model = replace(
        workload.model, name="qwen4moe", config={"preset": "35b-a3b"}, initialize=None
    )
    summary = parameter_summary(replace(workload, model=model))
    selected = [p for p in summary.parameters if p.trainable]
    indexers = [p for p in summary.parameters if ".mixer.indexer." in p.name]
    routers = [p for p in summary.parameters if p.name.endswith(".moe.router.weight")]
    assert len(selected) == 39 and summary.trainable_parameters == 1_694_831_296
    assert len(indexers) == 30 and all(not p.trainable for p in indexers)
    assert len(routers) == 40 and all(not p.trainable for p in routers)
    assert {p.name for p in selected if p.name.endswith(".moe.shared.gate.weight")} == {
        "blocks.38.moe.shared.gate.weight",
        "blocks.39.moe.shared.gate.weight",
    }
    assert {p.name.split(".")[1] for p in selected} == {"38", "39"}
    assert model.lora is None
