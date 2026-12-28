"""Invariants for offline device-budget reports and the benchmark links."""

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from localmotion.reporting.memory import (
    MemorySeries,
    configuration,
    observation,
    write_report,
)
from tools.planning.memory_reports import __main__ as publisher
from tools.planning.memory_reports.__main__ import grid


@pytest.mark.parametrize("width,label", [(32, "EP32"), (8, "4 x EP8")])
def test_expert_groups_use_local_width(width, label):
    from localmotion_client.parallelism import expert_parallel

    layout = expert_parallel(32, experts=["bank"], ranks_per_expert_group=width)
    result = configuration(
        layout.to_dict(),
        {
            "microbatch_size": 8192,
            "build": {"chunking": None, "graph_pair_policy": None},
        },
        {"depth": 1, "breadth": 8},
    )
    assert result["layout"] == label


def test_replay_is_confirmed_work_only():
    summary = dict(
        seconds=10,
        idle_percent=12.25,
        recompute_percent=21.5,
        mixed_percent=5,
        unclassified_percent=3,
    )
    point = observation(summary, 4 << 30, 8 << 30, ["recompute", "save"])
    assert point["effective"] == 66.25
    assert (point["saved"], point["groups"]) == (1, 2)
    summary["recompute_percent"] = None
    assert observation(summary, 0, 0, [])["effective"] is None


def test_budget_winners_and_ties(tmp_path):
    settings = {
        "global_batch": {
            "limits": {"token_capacity": 8192, "max_sequence_length": 1024}
        },
        "memory": {"device_gib": 12, "spill_gib": 32},
        "parallelism": {"ranks_per_replica": 1, "num_replicas": 1},
        "build": {
            "microbatch_size": 8192,
            "build": {"chunking": None, "graph_pair_policy": None},
        },
        "data_ordering": {"depth": 1, "breadth": 1},
    }
    original = configuration(
        settings["parallelism"], settings["build"], settings["data_ordering"]
    )
    other = {**original, "microbatch": 4096, "breadth": 2}
    results = {
        6: [(other, None), (original, None)],
        8: [(other, {"seconds": 7}), (original, None)],
        12: [(other, {"seconds": 6}), (original, {"seconds": 6})],
        16: [(original, {"seconds": 6}), (other, {"seconds": 5})],
        24: [(other, {"seconds": 5.5}), (original, {"seconds": 5.5})],
    }

    def chart(seconds):
        series = MemorySeries(settings)
        for budget, rows in results.items():
            index = series.append(budget, rows)
            if index is not None:
                assert series.variants[series.points[-1]["variant"]] == rows[index][0]
        return series.report(
            title="Example </script>", gpu="RTX 5090", ranks=1, baseline_seconds=seconds
        )

    data = chart(6)
    assert data["points"][0] == {"budget": 6}
    assert data["variants"] == [other, original]
    assert [p["variant"] for p in data["points"][1:]] == [0, 1, 0, 0]
    # Schedule identity survives reordering, including gaps and non-winning times.
    series = {
        s["config"]["microbatch"]: [p and p["seconds"] for p in s["samples"]]
        for s in data["series"]
    }
    assert series == {4096: [None, 7, 6, 5, 5.5], 8192: [None, None, 6, 6, 5.5]}
    # Preserve a slower independent search at a higher budget.
    assert data["points"][-1]["seconds"] == 5.5
    output = tmp_path / "memory.html"
    write_report(data, output)
    assert "Example </script>" not in output.read_text()
    write_report(data, output, related_runs=[(16, "other-run")])
    assert '"related_runs": [[16, "other-run"]]' in output.read_text()
    for budget in (6, 12, 18):
        with pytest.raises(ValueError, match="distinct feasible"):
            write_report(data, output, related_runs=[(budget, "other-run")])
    with pytest.raises(ValueError, match="directory name"):
        write_report(data, output, related_runs=[(16, "../other-run")])
    with pytest.raises(ValueError, match="saved Plan"):
        chart(5)
    results[16][1] = results[16][0]
    with pytest.raises(ValueError, match="distinct candidates"):
        chart(6)


def _benchmark_rows(markdown):
    for table in re.findall(r"<table>.*?</table>", markdown, re.DOTALL):
        group = sweep = 0
        for row in ET.fromstring(table).findall("tbody/tr"):
            cells = row.findall("td")
            first = not group
            if first:
                model, hardware, *cells = cells
                group = int(model.get("rowspan", "1"))
                assert group == int(hardware.get("rowspan", "1")) > 0
            if not sweep:
                sizes, host, memory, device, throughput, flops, links = cells
                sweep = int(sizes.get("rowspan", "1"))
                assert 0 < sweep == int(memory.get("rowspan", "1")) <= group
            else:
                host, device, throughput, flops, links = cells
            if first or host.text != "—":
                host_gib = int(host.text)
            assert int(throughput.findtext("strong").replace(",", "")) > 0
            assert float(flops.text) > 0
            assert [link.text for link in links] == ["Plan", "Runtime", "Code"]
            yield (
                hardware.text,
                host_gib,
                sizes.text,
                int(device.text),
                {a.text: a.attrib["href"] for a in [*links, *memory]},
            )
            sweep -= 1
            group -= 1
        assert group == sweep == 0


def test_benchmark_rows_link_matching_offline_reports(tmp_path):
    root = Path(__file__).resolve().parents[3]
    urls = set()
    runs = {}
    links_by_sweep = {}
    rows = _benchmark_rows((root / "docs/benchmarks.md").read_text())
    for hardware, spill, sizes, device, links in rows:
        assert set(links) == {"Code", "Plan", "Runtime", "Memory Sweep"}
        base, filename = links["Plan"].rsplit("/", 1)
        assert filename == "plans.html" and base not in urls
        assert links["Runtime"] == f"{base}/runtime.html"
        urls.add(base)
        reports = root / "docs/_extra/reports"
        folder = reports / base.split("/")[-1]
        assert (folder / "plans.html").is_file() and (folder / "runtime.html").is_file()
        prefix = base.rsplit("/", 1)[0]
        sweep = links["Memory Sweep"].split("/")[-2]
        assert links["Memory Sweep"] == f"{prefix}/{sweep}/memory.html"
        path = reports / sweep / "memory.html"
        payload = re.search(
            r'<script type="application/json" id="data">(.*?)</script>',
            path.read_text(),
        )[1]
        data = json.loads(payload)
        assert hardware == f"{data['ranks']} \N{MULTIPLICATION SIGN} {data['gpu']}"
        assert data["spill"] == spill
        assert sizes == " / ".join(
            f"{n // 2**20}M" if n % 2**20 == 0 else f"{n // 1024}K"
            for n in (data["sequence"], data["tokens"])
        )
        links_by_sweep[sweep] = {data["reference"]: sweep} | dict(
            data.get("related_runs", [])
        )
        runs.setdefault(sweep, {})[device] = folder.name
        budgets = [point["budget"] for point in data["points"]]
        assert budgets == sorted(set(budgets))
        assert set(grid(data["gpu"])) <= set(budgets)
        assert budgets[-1] == (80 if data["gpu"] == "H100" else 32)
        assert data["points"][budgets.index(device)]["seconds"] > 0
        series = data["series"]
        assert len(series) == data["candidates"]
        assert len({json.dumps(s["config"], sort_keys=True) for s in series}) == len(
            series
        )
        assert all(len(s["samples"]) == len(budgets) for s in series)
        for i, p in enumerate(data["points"]):
            fits = [s["samples"][i] for s in series if s["samples"][i] is not None]
            if "seconds" not in p:
                assert set(p) == {"budget"} and not fits
                continue
            assert p["seconds"] == min(row["seconds"] for row in fits)
            for row in fits:
                assert row["execution"] <= p["budget"] and row["spill"] <= spill
                assert row["effective"] == pytest.approx(
                    100 - row["idle"] - row["recompute"]
                )
            config = data["variants"][p["variant"]]
            winner = next(s for s in series if s["config"] == config)["samples"][i]
            assert winner.items() <= p.items()
        # A stale copy must not silently lose report changes.
        regenerated = tmp_path / "memory.html"
        write_report(data, regenerated)
        assert regenerated.read_bytes() == path.read_bytes()
    assert runs == links_by_sweep
    assert urls


def test_pretraining_comparison_links_the_sweep_and_plan_that_ran():
    root = Path(__file__).resolve().parents[3]
    readme = (root / "README.md").read_text()
    index = (root / "docs/index.rst").read_text()
    folder = "reports/qwen3-30b-8xh100-20gib"

    def report(name):
        path = f"{folder}/{name}.html"
        assert f"](https://localmotion.readthedocs.io/en/latest/{path})" in readme
        assert f"<{path}>" in index
        html = (root / "docs/_extra" / path).read_text()
        return json.loads(
            re.search(r'<script [^>]*id="data"[^>]*>(.*?)</script>', html, re.S)[1]
        )

    sweep, plans, runtime = map(report, ("memory", "plans", "runtime"))
    budget = sweep["reference"]
    assert budget == 20 and not sweep.get("standalone")
    point = next(p for p in sweep["points"] if p["budget"] == budget)
    assert "rows" in plans, "Expected the single plan used for the comparison"
    config = next(r["values"] for r in plans["rows"] if r["kind"] == "configuration")
    assert config["memory"] == {"device_gib": budget, "spill_gib": sweep["spill"]}
    invocation = runtime["rows"][0]["values"]
    assert invocation["batch_tokens"] == sweep["tokens"]
    assert invocation["completed_updates_before"] == 6
    assert len(plans["views"]) == sweep["ranks"]
    plan = next(v for v in plans["views"] if v["rank"] == invocation["rank"])
    assert plan["id"] == invocation["plan"]
    prediction = next(v for v in runtime["views"] if v["data"]["view"] == "simulated")
    assert plan["data"]["summary"] == prediction["data"]["summary"]
    assert point["seconds"] == plan["data"]["end_seconds"]


@pytest.mark.parametrize("historical", [False, True])
def test_publisher_delegates_to_engine(monkeypatch, tmp_path, historical):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(publisher, "write_memory_report", record)
    argv = [
        "memory_reports",
        str(tmp_path),
        str(tmp_path / "memory.html"),
        "--title",
        "Training",
        "--gpu",
        "H100",
        "--also-run",
        "24",
        "other-run",
    ]
    if historical:
        argv.extend(
            [
                "--reference-gib",
                "10",
                "--tokens-per-update",
                "65536",
                "--spill-gib",
                "96",
            ]
        )
    monkeypatch.setattr(sys, "argv", argv)
    publisher.main()
    ((args, kwargs),) = calls
    assert args == (tmp_path / "measurements.lm", tmp_path / "memory.html")
    assert kwargs["related_runs"] == [(24, "other-run")]
    assert set(grid("H100")) <= set(kwargs["device_gib"])
    if historical:
        assert kwargs["reference_plan"] is None
        assert kwargs["reference_gib"] == 10 and kwargs["spill_gib"] == 96
        assert kwargs["global_batch"].limits["token_capacity"] == 65536
    else:
        assert kwargs["reference_plan"] == tmp_path / "plans.lm"
        assert kwargs["global_batch"] is None
