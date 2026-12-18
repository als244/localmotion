"""Automatic measurement must cover repeated forms without a Cartesian product."""

from types import SimpleNamespace

import torch

from localmotion.communication.overlap import OverlapRoute
from localmotion.communication.requests import CollectiveRequest
from localmotion.measurement.overlap_probe import _Probe
from localmotion.measurement.overlap_selection import selected_routes
from localmotion.schema import TASK_FORM_KEY


def route(n, *, inplace=False, uses=1):
    request = CollectiveRequest("reduce_scatter", (1, 0), n, "torch.float32", inplace)
    return OverlapRoute(
        "inplace" if inplace else "separate",
        n // 2,
        n / 1e9,
        (request,),
        not inplace,
        uses,
    )


def test_reduction_probe_accounts_for_disjoint_output():
    group = SimpleNamespace(logical_rank=0, for_members=lambda ranks: ranks)
    for inplace in (True, False):
        r = route(512, inplace=inplace)
        assert r.buffer_bytes == (512 if inplace else 768)
        workspace = SimpleNamespace(
            buffer=torch.arange(r.buffer_bytes, dtype=torch.uint8), stream=None
        )
        probe = _Probe(r, group, workspace)
        ((name, out, source, ranks),) = probe.operations
        assert name == "reduce_scatter" and ranks == (1, 0)
        assert source.nbytes == 512 and out.nbytes == 256
        assert out.data_ptr() - source.data_ptr() == (256 if inplace else 512)


def test_expensive_repeated_forms_prioritized_over_rare_heavy_tensors():
    jobs = [
        {"stage": i, "forward": {TASK_FORM_KEY: "f"}, "backward": {TASK_FORM_KEY: "b"}}
        for i in range(30)
    ]
    jobs.extend(
        [
            {"stage": 30, "forward": {TASK_FORM_KEY: "head"}},
            {"optimizer": {TASK_FORM_KEY: "update"}},
        ]
    )
    timings = {"f": 1.0, "b": 3.0, "head": 2.0, "update": 10.0}
    routes = (
        route(32),
        route(64, uses=100),
        route(256, uses=50),
        route(1024),
        route(128, inplace=True),
    )
    selected = selected_routes(jobs, routes, timings, provider_groups=True)
    assert selected["f"] == selected["b"] == (routes[1], routes[2], routes[4])
    assert selected["head"] == selected["update"] == ()
    dp = selected_routes(jobs, routes, timings, provider_groups=False)
    assert dp["head"] == dp["update"] == (routes[4],)


def test_automatic_sampling_prefers_present_tasks_before_expanded_variants():
    jobs = [
        {
            "stage": 0,
            "forward": {TASK_FORM_KEY: "f"},
            "backward": {TASK_FORM_KEY: str(i)},
        }
        for i in range(10)
    ]
    timings = {"f": 1.0, **{str(i): i + 1.0 for i in range(10)}}
    selected = selected_routes(
        jobs, (route(32),), timings, provider_groups=True, active={"f", "0", "1"}
    )
    assert {key for key, value in selected.items() if value} == {
        "f",
        "0",
        "1",
        "9",
        "8",
    }
