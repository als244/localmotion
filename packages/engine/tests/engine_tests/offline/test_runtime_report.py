"""Measured HTML and the matching simulation share the existing occupancy renderer."""

import json
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest

from engine_tests.offline._example import communication, options
from engine_tests.offline._example import measured as example_program
from localmotion import MemoryBudgets, Parallelism, plan_program
from localmotion.communication.info import CommunicationInfo
from localmotion.reporting import occupancy
from localmotion.reporting.bandwidth import bandwidth_details
from localmotion.reporting.runtime import runtime_html
from localmotion.reporting.training_plans import (
    _write_plan_views,
    plan_views,
    shared_plan_views,
)


def evidence(plan):
    return {
        "tasks": {
            row.task_id: {
                "task_id": row.task_id,
                "compute": {
                    "compute_started_at_seconds": row.start_ns * 3e-9,
                    "compute_finished_at_seconds": row.end_ns * 3e-9,
                },
            }
            for row in plan.timeline.task_intervals
        },
        "transfers": {
            direction: {
                str(row.sequence): {
                    "sequence": row.sequence,
                    "alias_group_id": row.alias_group_id,
                    "transfer_id": f"{direction}_{row.sequence}",
                    "bytes": row.bytes,
                    "lane": {
                        "lane_started_at_seconds": row.start_ns * 3e-9,
                        "lane_finished_at_seconds": row.end_ns * 3e-9,
                    },
                }
                for row in plan.timeline.transfer_intervals
                if row.direction == direction
            }
            for direction in ("fetch", "evict")
        },
    }


def test_runtime_html_uses_measured_clocks_and_preserves_saved_plan_identity():
    plan = plan_program(
        example_program(),
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=communication(),
        search_options=options(),
    )
    invocation = {
        "operation": "step",
        "rank": 0,
        "plan": "</script><script>unsafe</script>",
    }
    html = runtime_html(
        plan, evidence(plan), invocation=invocation, max_bytes=1 << 20
    ).decode()
    payload = json.loads(
        html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    )
    measured, predicted = [view["data"] for view in payload["views"]]
    assert payload["parameter_summary"] is None  # an older, low-level Program
    for view in (measured, predicted):
        for direction in ("fetch", "evict"):
            (parent,) = view[direction]
            (phase,) = view["transfer_phases"][direction]
            assert (phase["alias_group_id"], phase["sequence"]) == (
                parent[4],
                parent[6],
            )
            assert view["transfer_names"][parent[7]] == "linear.weight"
    assert payload["rows"][0]["values"] == invocation
    assert measured["view"] == "traced" and predicted["view"] == "simulated"
    assert measured["summary"]["seconds"] == pytest.approx(
        3 * predicted["summary"]["seconds"]
    )
    assert measured["compute"] != predicted["compute"]
    # A trace recorded without its request's tokens states no token rate.
    assert measured["summary"]["tokens_per_second"] is None
    assert predicted["summary"]["tokens_per_second"] is None
    assert measured["allocation"] == predicted["allocation"] == plan.summary
    assert (
        measured["bandwidth"]
        == predicted["bandwidth"]
        == bandwidth_details(plan.communication_info, 0)
    )
    assert "Invocation metadata" not in html
    assert "</script><script>unsafe" not in html
    assert "Memory occupancy is reconstructed" in html
    with pytest.raises(ValueError, match="admitted report bytes"):
        runtime_html(plan, evidence(plan), invocation=invocation, max_bytes=100)


def test_bandwidth_uses_measured_payloads_and_distinguishes_link_scopes():
    topology = {"a": (0, 1), "b": (2, 3)}

    def sample(ranks, size, duration):
        return {
            "operation": "all_gather",
            "ranks": ranks,
            "tensor_bytes": size,
            "dtype": "float32",
            "duration_seconds": duration,
            "setup": {"device": "gpu"},
            "topology": topology,
        }

    local = sample([0, 1], 256, 2e-6)
    info = CommunicationInfo(
        10e9,
        12e9,
        evict_concurrent_bytes_per_second=9e9,
        scale_out_bytes_per_second=25e9,
        metadata={"observations": [{"bytes": 256}]},
        topology=topology,
        measurements=(
            local,
            sample([0, 1], 256, 4e-6),
            sample([0, 1], 32, 8e-6),
            sample([0, 2], 128, 1e-6),
            sample([0, 1, 2, 3], 256, 5e-6),
            sample([1, 3], 512, 1e-6),
            sample([0, 2], 512, 0),
        ),
    )
    details = bandwidth_details(info, 0)
    assert details["copy_source"] == "measured"
    assert details["copies"] == {
        "fetch": {"solo": 10e9, "bidirectional": None},
        "evict": {"solo": 12e9, "bidirectional": 9e9},
    }
    assert details["links"] == {"scale_out": 25e9}
    rows = {r["scope"]: r for r in details["collectives"]}
    assert rows.keys() == {"scale_up", "scale_out", "mixed"}
    assert rows["scale_up"]["payload_bytes"] == 256
    assert rows["scale_up"]["min_bytes_per_second"] == 256 / 4e-6
    assert rows["scale_up"]["max_bytes_per_second"] == 256 / 2e-6
    assert rows["scale_out"]["payload_bytes"] == 128
    assert rows["mixed"]["ranks"] == 4

    # A user can reprice timings without changing the recorded observations.
    edited = replace(
        info,
        metadata={"timing_kind": "estimated"},
        measurements=(
            {
                **local,
                "duration_seconds": 1e-12,
                "per_rank": [
                    {"logical_rank": 0, "duration_seconds": 3e-6},
                    {"logical_rank": 1, "duration_seconds": 5e-6},
                ],
            },
            sample([0, 2], 4096, 1e-12),
        ),
    )
    changed = bandwidth_details(edited, 0)
    assert changed["copy_source"] == "planned"
    assert len(changed["collectives"]) == 1
    assert changed["collectives"][0]["max_bytes_per_second"] == 256 / 5e-6


def test_each_view_states_its_own_tokens_over_its_own_time():
    plan = plan_program(
        example_program(),
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=communication(),
        search_options=options(),
    )
    invocation = {
        "operation": "step",
        "rank": 0,
        "plan": "plan",
        "batch_tokens": 900,
        "scheduled_tokens": 1024,
    }
    html = runtime_html(
        plan, evidence(plan), invocation=invocation, max_bytes=1 << 20
    ).decode()
    payload = json.loads(
        html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    )
    measured, predicted = [view["data"]["summary"] for view in payload["views"]]
    # The trace is timed against what the request supplied; the saved Plan is
    # priced for what its candidate schedules, padding included.
    assert measured["tokens_per_second"] == pytest.approx(900 / measured["seconds"])
    assert predicted["tokens_per_second"] == pytest.approx(1024 / predicted["seconds"])
    assert measured["tokens_per_second_per_gpu"] == measured["tokens_per_second"]
    assert predicted["tokens_per_second_per_gpu"] == predicted["tokens_per_second"]


def test_every_view_carries_its_plans_alternatives_and_the_trace_its_times():
    plan = plan_program(
        example_program(),
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=communication(),
        search_options=options(),
    )
    html = runtime_html(
        plan,
        evidence(plan),
        invocation={"operation": "step", "rank": 0, "plan": "plan"},
        max_bytes=1 << 20,
    ).decode()
    payload = json.loads(
        html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    )
    measured, predicted = [view["data"]["alternatives"] for view in payload["views"]]
    rows = [
        row
        for found in (measured, predicted)
        for row in (
            *found["single"],
            *(
                task
                for form in found["forms"]
                for option in form["options"]
                for task in option["tasks"]
            ),
        )
    ]
    assert rows and len(rows) % 2 == 0
    # The same tasks on both views; only the trace observed any time.
    half = len(rows) // 2
    assert [row.keys() for row in rows[:half]] == [row.keys() for row in rows[half:]]
    assert any(row["measured"] for row in rows[:half])
    assert not any(row["measured"] for row in rows[half:])
    assert measured["options"] == predicted["options"]
    chosen = {choice.group_id: choice.option_id for choice in plan.selections}
    assert sum(
        option["chosen"] for form in predicted["forms"] for option in form["options"]
    ) == len(chosen)


def test_shared_plan_views_preserve_rank_measurements_and_token_counts(monkeypatch):
    topology = {"host": (0, 1, 2)}
    sample = {
        "operation": "all_gather",
        "ranks": [0, 1],
        "tensor_bytes": 256,
        "dtype": "float32",
        "duration_seconds": 4e-6,
        "setup": {"device": "gpu"},
        "topology": topology,
    }
    measured = example_program()
    program = replace(
        measured.program,
        parallelism=Parallelism(num_replicas=3),
        bindings={**measured.program.bindings, "kind": "forward", "weight_shards": {}},
    )
    plan = plan_program(
        replace(measured, program=program),
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=replace(
            communication(), topology=topology, measurements=(sample,)
        ),
        search_options=options(),
    )
    members = (0, 1, 2)
    prepared = SimpleNamespace(plans={rank: {"step": plan} for rank in members})
    counts = {(0, "step"): 128, (1, "step"): 256, (2, "step"): 128}
    expected = {
        (rank, "step", mode): payload
        for rank in members
        for mode, payload in plan_views(prepared, rank, "step", counts)
    }
    attributed = []
    original = occupancy.attribute

    def attribute(*args, **kwargs):
        attributed.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(occupancy, "attribute", attribute)
    actual = {
        (rank, identity, mode): payload
        for rank, identity, mode, payload in shared_plan_views(prepared, counts)
    }
    assert actual == expected
    assert len(attributed) == 2 * len({mode for _, _, mode in expected})
    rows = [json.loads(actual[rank, "step", "fresh"]) for rank in members]
    assert (
        rows[0]["bandwidth"]["collectives"] and not rows[2]["bandwidth"]["collectives"]
    )
    assert (
        rows[1]["summary"]["tokens_per_second"]
        == 2 * rows[0]["summary"]["tokens_per_second"]
    )


def test_plan_html_shares_only_equal_timelines_in_display_order():
    def record(rank, mode="fresh", *, bandwidth=25, tokens=128):
        return (
            rank,
            "step",
            mode,
            {
                "plan": f"Rank {rank} · </script> · {mode}",
                "bandwidth": {"fetch": bandwidth},
                "summary": {"tokens_per_second": tokens},
            },
        )

    records = [
        record(0),
        record(0, "accumulated", tokens=256),
        record(1, bandwidth=50),
        record(2),
        record(2, "accumulated", tokens=256),
    ]
    output = BytesIO()
    _write_plan_views(reversed(records), output)
    assert b"</script>" not in output.getvalue()
    views = json.loads(output.getvalue())
    assert [v.get("same_as") for v in views] == [None, None, None, 0, 1]
    for view, (rank, identity, mode, data) in zip(views, records, strict=True):
        assert (view["rank"], view["id"], view["mode"]) == (rank, identity, mode)
        if "same_as" in view:
            assert set(view["data"]) == {"plan"}
            view["data"] = {**views[view["same_as"]]["data"], **view["data"]}
        assert view["data"] == data
