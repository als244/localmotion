"""The offline plan comparison preserves each schedule across HTML encodings."""

import base64
import gzip
import json
import random
import re
from dataclasses import replace
from pathlib import Path

from localmotion.reporting.plan_variants import write_variant_report
from localmotion_client.parallelism import data_parallel, expert_parallel


def test_report_labels_match_the_entire_parallelism_declaration(tmp_path: Path):
    dp = data_parallel(8, fields=[["tokens"]])
    ep = expert_parallel(8, experts=["layers.*.experts.*"])
    custom = replace(ep, groups={**ep.groups, "checkpoints": ep.groups["local"]})
    groups = expert_parallel(8, ranks_per_expert_group=4, experts=["up", "down"])
    sharded = replace(
        groups,
        default_parameter_storage=dp.default_parameter_storage,
        parameter_storage={
            key: replace(storage, compute_weights="sharded")
            for key, storage in groups.parameter_storage.items()
        },
    )
    partial = replace(
        sharded,
        parameter_storage={
            **sharded.parameter_storage,
            "down": groups.parameter_storage["down"],
        },
    )
    rows = [
        ({"layout": name, "settings": {"parallelism": layout.to_dict()}}, None)
        for name, layout in [
            ("data", dp),
            ("experts", ep),
            ("custom", custom),
            ("groups", groups),
            ("sharded", sharded),
            ("partial", partial),
        ]
    ]
    page = tmp_path / "plans.html"
    write_variant_report(rows, page, expand_comparison=True)
    match = re.search(
        r'<script id="data" type="application/json">([^<]+)</script>', page.read_text()
    )
    assert match is not None
    manifest = json.loads(match[1])
    assert manifest["layout_labels"] == {
        "data": "Data parallel (DP8)",
        "experts": "Expert parallel (EP8)",
        "groups": "Expert parallel (2 groups of 4 ranks)",
        "sharded": "Expert parallel (2 x EP4, sharded weights)",
    }
    assert manifest["expand_comparison"] is True


def test_grouped_report_round_trips_small_large_and_infeasible_cases(tmp_path: Path):
    small = tmp_path / "small.json"
    large = tmp_path / "large.json"
    small.write_text('{"views":[]}')
    large.write_text(json.dumps({"data": random.Random(0).randbytes(1024**2).hex()}))
    rows = [{"name": "small"}, {"name": "large"}, {"name": "infeasible"}]
    page = tmp_path / "plans.html"
    write_variant_report(list(zip(rows, [small, large, None], strict=True)), page)

    html = page.read_bytes()
    assert b'<script type="application/json" id="case-0">' + small.read_bytes() in html
    match = re.search(rb'id="case-1" data-encoding="gzip">([^<]+)</script>', html)
    assert match is not None
    assert (
        gzip.decompress(base64.b64decode(match[1], validate=True)) == large.read_bytes()
    )
    assert b'id="case-2"' not in html
