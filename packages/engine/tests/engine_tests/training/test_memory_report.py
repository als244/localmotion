"""The interactive report selects the exact schedule handed to bundle admission."""

import json
import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from engine_tests.training.test_preparation_templates import inventory
from localmotion import MemoryReport, PlanningInputs, write_memory_report
from localmotion.planning.memory_search import SearchOptions
from localmotion.planning.memory_search.algorithms.pressurefit import (
    PressureFit,
    PressureFitOptions,
)
from localmotion.step.ordering import StepDataOrdering
from localmotion.training.preparation.capture.templates import TemplateUse
from localmotion.training.preparation.offline import memory_report as api
from localmotion.training.preparation.planning.requests import PlanningRequest
from localmotion_client import BatchConfig, Memory
from localmotion_client.parallelism import context_parallel, data_parallel


def _inputs():
    batch = BatchConfig(limits={"token_capacity": 8192, "max_sequence_length": 2048})
    config = SimpleNamespace(
        operations=[
            SimpleNamespace(operation="step", to_dict=lambda: {"operation": "step"})
        ],
        batches=(batch,),
        parallelism=data_parallel(1),
        worker_memory=lambda rank: Memory(12, 32),
        preparation=SimpleNamespace(
            planning=SimpleNamespace(search=SearchOptions().to_dict())
        ),
    )
    requests, candidates, descriptions = {}, {}, {}
    # Short calls must never win the comparison with full updates.
    for name, size, count in (("a", 8192, 1), ("b", 4096, 2), ("short", 4096, 1)):
        request = PlanningRequest(
            0, TemplateUse(name, "step", count), StepDataOrdering(1, count)
        )
        requests[request.id] = request
        candidates[name] = (request.id,)
        descriptions[name] = {
            "capacities": {"token_capacity": size * count},
            "build": {
                "microbatch_size": size,
                "build": {"chunking": None, "graph_pair_policy": None},
            },
        }
    return PlanningInputs(config, {}, {}, requests, candidates, descriptions)


@pytest.fixture
def measured(monkeypatch):
    inputs = _inputs()
    monkeypatch.setattr(api, "measured_layouts", lambda *_: iter([("default", inputs)]))
    monkeypatch.setattr(
        api, "representative_sources", lambda *_args, **_kwargs: {"a": "a", "b": "b"}
    )
    attempted = {}

    def estimate(candidate, budget, spill):
        assert spill == 32
        assert (budget, candidate.key) not in attempted
        plan = attempted[budget, candidate.key] = object()
        if budget < 6:
            return None
        # b wins at 6 GiB. It should retain the tie at 8 GiB after refinement.
        seconds = 2 if candidate.key == "a" and budget < 8 else 1
        return {"seconds": seconds}, plan

    monkeypatch.setattr(api._Candidate, "estimate", estimate)
    return inputs, attempted


def _data(result):
    return json.loads(
        re.search(r'id="data">(.*?)</script>', result.path.read_text())[1]
    )


def test_chart_only_uses_measurements_and_infers_host_and_batch(
    measured, tmp_path, monkeypatch
):
    _, attempted = measured
    monkeypatch.setattr(api, "load_registry", lambda *_: pytest.fail("loaded workload"))
    monkeypatch.chdir(tmp_path)
    result = write_memory_report(device_gib=[8, 4], refine_gib=1)
    assert isinstance(result, MemoryReport)
    assert result.path == tmp_path / "memory.html"
    assert not result.plans and not (tmp_path / "plans.lm").exists()
    assert result.seconds == {4: None, 5: None, 6: 1, 8: 1}
    data = _data(result)
    assert data["standalone"] and data["reference"] is None
    assert (data["tokens"], data["sequence"], data["spill"]) == (8192, 2048, 32)
    assert len(attempted) == 8 and len(data["series"]) == 2
    assert [v["microbatch"] for v in data["variants"]] == [4096]
    assert data["points"][-1]["ties"] == 2


def test_explicit_search_applies_to_every_layout_and_budget(tmp_path, monkeypatch):
    cfg = inventory(operations={"step": ["metrics"]}).layouts.setup.config
    original = _inputs()
    inputs = replace(original, config=replace(cfg, batches=original.config.batches))
    layouts = [
        (key, replace(inputs, candidates={key: inputs.candidates[key]}))
        for key in ("a", "b")
    ]
    monkeypatch.setattr(api, "measured_layouts", lambda *_: iter(layouts))
    monkeypatch.setattr(
        api, "representative_sources", lambda *a, **kw: {"a": "a", "b": "b"}
    )
    options = PressureFitOptions(residency_strategies=("tight-transfer",))
    search = SearchOptions(algorithm=PressureFit(options), workers=3)
    seen = set()

    def estimate(case, budget, spill):
        seen.add((case.layout, budget))
        assert case.search.workers == 1
        assert case.search.resolved_algorithm.options == options
        phase = case.inputs.config.preparation
        assert phase.origins["planning.search"] == "explicit"
        assert (
            SearchOptions.from_dict(phase.planning.search, "search").to_dict()
            == search.to_dict()
        )

    monkeypatch.setattr(api._Candidate, "estimate", estimate)
    output = tmp_path / "report.html"
    write_memory_report(destination=output, device_gib=[5, 6], search=search)
    assert seen == {(layout, g) for layout, _ in layouts for g in (5, 6)}
    assert inputs.config.preparation == cfg.preparation
    with pytest.raises(TypeError, match="SearchOptions"):
        write_memory_report(destination=output, device_gib=5, search=options)


def test_export_reuses_the_chart_winner_and_requires_validation(
    measured, tmp_path, monkeypatch
):
    _, attempted = measured
    archive, output = tmp_path / "plans.lm", tmp_path / "memory.html"
    monkeypatch.setattr(api, "load_registry", lambda *_: object())

    def save(candidate, plan, memory, path, registry):
        assert candidate.key == "b"
        assert attempted[memory.device_gib, "b"] is plan
        path.write_bytes(b"winner")
        return {
            "name": f"winner-{memory.device_gib:g}",
            "settings": {"memory": memory.to_dict()},
            "estimated_step_seconds": 1,
            "worker_memory": [],
            "alternative": False,
        }

    def reject(staged, registry):
        assert staged.exists() and not archive.exists()
        raise ValueError("incompatible executable")

    monkeypatch.setattr(api._Candidate, "save", save)
    monkeypatch.setattr(api, "validate_archive", reject)
    with pytest.raises(ValueError, match="incompatible executable"):
        write_memory_report(destination=output, device_gib=[4, 6, 8], plans=archive)
    assert not output.exists() and not archive.exists()
    attempted.clear()
    monkeypatch.setattr(api, "validate_archive", lambda *_: None)
    result = write_memory_report(
        destination=output, device_gib=[4, 6, 8], plans=archive
    )
    assert archive.is_file() and set(result.plans) == {6, 8}
    for row in _data(result)["points"][1:]:
        plan = result.plans[row["budget"]]
        assert row["plan"] == plan.name
        assert row["seconds"] == plan.estimated_step_seconds


def test_no_fits_and_invalid_inputs(measured, tmp_path):
    inputs, _ = measured
    output = tmp_path / "memory.html"
    result = write_memory_report(destination=output, device_gib=2)
    assert result.seconds == {2: None}
    assert _data(result)["points"] == [{"budget": 2}]
    with pytest.raises(ValueError, match="distinct paths"):
        write_memory_report(output, output, device_gib=2)
    for budgets in ([0], [], [8, 8], [float("nan")], [True]):
        with pytest.raises(ValueError, match="device_gib"):
            write_memory_report(destination=output, device_gib=budgets)
    with pytest.raises(ValueError, match="distinct positive token_capacity"):
        write_memory_report(
            destination=output,
            device_gib=8,
            global_batch=[BatchConfig(limits={"token_capacity": 4096})] * 2,
        )
    inputs.config.batches = ()
    with pytest.raises(ValueError, match="provide global_batch"):
        write_memory_report(destination=output, device_gib=8)


def test_multiple_batches_do_not_compete_for_one_winner(
    measured, tmp_path, monkeypatch
):
    inputs, _ = measured
    targets = [
        inputs.config.batches[0],
        BatchConfig(limits={"token_capacity": 4096, "max_sequence_length": 2048}),
    ]
    monkeypatch.setattr(api, "load_registry", lambda *_: object())

    def bind(record, batch, get_registry, *, export):
        assert export and record is inputs
        config = SimpleNamespace(**{**vars(record.config), "batches": (batch,)})
        return replace(record, config=config)

    seen = []

    def estimate(case, budget, spill):
        seen.append((case.key, budget))
        if budget == 6 and case.key != "short":
            return None
        return {"seconds": 2 if case.key == "short" else 3}, object()

    def save(case, plan, memory, path, registry):
        path.write_bytes(case.key.encode())
        return {
            "name": f"winner-{memory.device_gib:g}",
            "settings": {
                "memory": memory.to_dict(),
                "global_batch": case.inputs.config.batches[0].to_dict(),
            },
            "estimated_step_seconds": 2 if case.key == "short" else 3,
            "worker_memory": [],
            "alternative": False,
        }

    monkeypatch.setattr(api, "_bind", bind)
    monkeypatch.setattr(
        api,
        "representative_sources",
        lambda *_args, **_kwargs: {k: k for k in ("short", "a", "b")},
    )
    monkeypatch.setattr(api._Candidate, "estimate", estimate)
    monkeypatch.setattr(api._Candidate, "save", save)
    monkeypatch.setattr(api, "validate_archive", lambda *_: None)
    result = write_memory_report(
        destination=tmp_path / "multi.html",
        device_gib=[6, 8],
        global_batch=targets,
        plans=tmp_path / "plans.lm",
    )
    assert len(seen) == len(set(seen)) == 6
    assert result.batches[8192].seconds == {6: None, 8: 3}
    assert result.batches[4096].seconds == {6: 2, 8: 2}
    assert [row["tokens"] for row in _data(result)["batches"]] == [8192, 4096]
    for tokens, batch in result.batches.items():
        for budget, plan in batch.plans.items():
            assert plan.alternative and str(tokens) in plan.name
            assert plan.settings["global_batch"]["limits"]["token_capacity"] == tokens
            assert plan.estimated_step_seconds == batch.seconds[budget]
    with pytest.raises(ValueError, match=r"select report\.batches"):
        _ = result.plans


def test_budget_marker_is_optional_and_does_not_claim_replay(measured, tmp_path):
    output = tmp_path / "memory.html"
    result = write_memory_report(destination=output, device_gib=[8], reference_gib=4)
    assert result.seconds == {4: None, 8: 1}
    chart = _data(result)
    assert chart["highlight_only"] and chart["reference"] == 4
    assert chart["standalone"]


def test_archived_full_round_is_for_inspection_only():
    @dataclass(frozen=True)
    class Config:
        batches: tuple = ()

    inputs = _inputs()
    original = inputs.config.batches[0]
    description = {**inputs.descriptions["a"], "batch": original.to_dict()}
    archived = replace(inputs, config=Config(), descriptions={"a": description})
    target = BatchConfig(limits={"token_capacity": 8192})

    def unavailable():
        raise LookupError("workload unavailable")

    chart = api._bind(archived, target, unavailable, export=False)
    assert chart.config.batches == (original,) and not archived.config.batches
    with pytest.raises(LookupError, match="workload unavailable"):
        api._bind(archived, target, unavailable, export=True)
    with pytest.raises(LookupError, match="workload unavailable"):
        api._bind(
            archived,
            BatchConfig(limits={"token_capacity": 16384}),
            unavailable,
            export=False,
        )


def test_incompatible_capture_cannot_be_rebound(measured, tmp_path, monkeypatch):
    inputs, _ = measured
    monkeypatch.setattr(api, "load_registry", lambda _: object())
    monkeypatch.setattr(api, "for_global_batch", lambda *_: inputs)
    monkeypatch.setattr(
        api,
        "case_inventory",
        lambda *_: (inputs, SimpleNamespace(templates={"changed": object()}), ()),
    )
    html, archive = tmp_path / "memory.html", tmp_path / "plans.lm"
    for export in (None, archive):
        with pytest.raises(ValueError, match="capture inventory differ"):
            write_memory_report(
                destination=html,
                device_gib=8,
                global_batch=BatchConfig(limits={"token_capacity": 16384}),
                plans=export,
            )
    assert not html.exists() and not archive.exists()


def test_memory_scenario_is_visible_and_matches_reference(
    measured, tmp_path, monkeypatch
):
    from localmotion_client import OverlapRates, TransferRates

    scenario = TransferRates("slow", overlap=OverlapRates(compute=0.8), mode="missing")
    result = write_memory_report(
        tmp_path / "m.lm",
        tmp_path / "example.html",
        device_gib=8,
        communication=scenario,
    )
    data = _data(result)
    assert data["communication"] == scenario.to_dict()
    assert "80.00%" in str(data["timing_assumptions"])
    reference = SimpleNamespace(
        alternative=False,
        estimated_step_seconds=1,
        worker_memory=[{}],
        settings={"communication": scenario.to_dict()},
    )
    monkeypatch.setattr(api, "load_plans", lambda path: {"custom": reference})
    with pytest.raises(ValueError, match="communication differs"):
        write_memory_report(
            destination=tmp_path / "different.html",
            device_gib=8,
            reference_plan="calibrated.lm",
            communication=replace(scenario, mode="override"),
        )


def test_context_sweep_keeps_rank_plans_and_checks_collective_order(monkeypatch):
    inputs = _inputs()
    inputs.config.parallelism = context_parallel(data_parallel(2), size=2)
    first = inputs.requests[inputs.candidates["a"][0]]
    second = replace(first, rank=1, use=replace(first.use, template="other"))
    requests = {r.id: r for r in (first, second)}
    inputs = replace(
        inputs,
        requests=requests,
        candidates={"a": tuple(requests)},
        sources={
            t: SimpleNamespace(program=t, measurements=None) for t in ("a", "other")
        },
        communication={"a": None, "other": None},
    )
    reps = {"a": "a", "other": "other"}
    monkeypatch.setattr(api, "representative_sources", lambda *_, **kw: reps)
    monkeypatch.setattr(api, "instantiate_program", lambda use, p: p)
    monkeypatch.setattr(api, "apply_measurements", lambda p, _: p)
    searched = []

    def search(p, **kwargs):
        searched.append(p)
        rank = int(p == "other")
        return SimpleNamespace(
            timeline=SimpleNamespace(makespan_ns=(1 + rank) * 10**9),
            selections=(),
            execution_bytes=(5 - rank) << 30,
            spill_bytes=(7 + rank) << 30,
        )

    def occupancy(plan, *, rank):
        return {
            "summary": dict(
                seconds=plan.timeline.makespan_ns / 1e9,
                idle_percent=rank,
                recompute_percent=0,
                mixed_percent=0,
                unclassified_percent=0,
            )
        }

    def check(workers, plans):
        assert workers[0].main == first.id and workers[1].main == second.id
        assert plans[0][first.id] is not plans[1][second.id]

    monkeypatch.setattr(api, "plan_program", search)
    monkeypatch.setattr(api, "shared_memory", lambda plan, _: plan)
    monkeypatch.setattr(api, "occupancy_data", occupancy)
    monkeypatch.setattr(api, "_collectives", check)
    (case,) = api._candidates("default", inputs)
    assert case.label["layout"] == "CP2 on DP2"
    sample, plans = case.estimate(8, 12)
    assert searched == ["a", "other"]
    assert sample["seconds"] == 2 and sample["idle"] == 1
    assert (sample["execution"], sample["spill"]) == (5, 8)
    assert plans[first.id] is not plans[second.id]

    def mismatch(*_):
        raise api.PlanInfeasibleError("mismatch", kind="prepared_collective_order")

    monkeypatch.setattr(api, "_collectives", mismatch)
    assert case.estimate(8, 12) is None
    # Equivalent programs still need only one search and share their schedule.
    reps["other"] = "a"
    searched.clear()
    (shared,) = api._candidates("default", inputs)
    _, plans = shared.estimate(8, 12)
    assert searched == ["a"]
    assert plans[first.id] is plans[second.id]
