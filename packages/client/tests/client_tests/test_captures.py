"""Native report presence and completed-window evidence are distinct facts."""

from dataclasses import replace

import pytest

from localmotion_client import Execution
from localmotion_client.protocol.captures import (
    PROFILER_MEDIA_TYPE,
    ProfilerManifest,
    ProfilerWindow,
)
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.requests import ArtifactRef


@pytest.mark.parametrize(
    "profiler, expected",
    [
        (None, ()),
        ({}, (0, 1, 3)),
        ({"ranks": "all"}, tuple(range(6))),
        ({"ranks": [5, 2]}, (2, 5)),
        ({"ranks": []}, ()),
        ({"nodes": ["b"]}, (1, 4, 5)),
        ({"nodes": ["c", "a"]}, (0, 2, 3)),
    ],
)
def test_profiler_ranks_follow_placement(profiler, expected):
    execution = Execution.from_dict(Execution(profiler=profiler).to_dict())
    assert execution.profiler_ranks(["a", "b", "a", "c", "b", "b"]) == expected
    assert execution.to_dict()["profiler"] == profiler


@pytest.mark.parametrize(
    "profiler",
    [
        {"nodes": ["a"], "ranks": [0]},
        {"nodes": ["a", "a"]},
        {"nodes": ["other"]},
        {"nodes": []},
        {"nodes": "a"},
        {"ranks": [1, 1]},
        {"ranks": [True]},
        {"ranks": [-1]},
        {"ranks": [2]},
        {"ranks": "first"},
    ],
)
def test_invalid_profiler_selection(profiler):
    with pytest.raises(ValueError, match="profiler"):
        Execution(profiler=profiler).profiler_ranks(["a", "b"])


def test_nsight_manifest_requires_complete_window_history_and_report_bytes():
    window = ProfilerWindow(2, 2, "complete", 2, "history", "backward-1", "step-3")
    manifest = ProfilerManifest(
        "session",
        "run",
        0,
        ArtifactRef("plans", "a" * 64, 12),
        window,
        "ready",
        ArtifactRef("report", "b" * 64, 42, PROFILER_MEDIA_TYPE),
    )
    assert decode(encode(manifest)) == manifest
    for options in (
        {"report": None},
        {"report": replace(manifest.report, size_bytes=0)},
        {"report": replace(manifest.report, media_type="application/octet-stream")},
        {"window": replace(window, history_id=None)},
        {"window": replace(window, state="running", completed_updates=1)},
        {"rank": 65536},
        {"error": "error"},
        {"status": "pending"},
    ):
        with pytest.raises(ValueError):
            replace(manifest, **options)
    incomplete = replace(
        window, state="incomplete", completed_updates=1, error="worker exited"
    )
    failed = replace(
        manifest, status="failed", window=incomplete, error="partial capture"
    )
    assert decode(encode(failed)) == failed  # Partial native reports can be inspected.
    with pytest.raises(ValueError):
        replace(window, completed_updates=1)
    with pytest.raises(ValueError):
        replace(window, first_request=None)
    with pytest.raises(ValueError):
        replace(window, last_request=None)
    with pytest.raises(ValueError):
        replace(window, state="incomplete", error="x" * 1025)


def test_pending_and_missing_reports_do_not_fabricate_update_evidence():
    pending = ProfilerManifest(
        "session",
        "run",
        0,
        ArtifactRef("plans", "a" * 64, 12),
        ProfilerWindow(2, 2),
    )
    assert decode(encode(pending)) == pending
    missing = replace(
        pending,
        window=replace(pending.window, state="missing", error="window never started"),
        status="missing",
        error="collector produced no report",
    )
    assert decode(encode(missing)) == missing
    for options in (
        {"first_request": "step-2"},
        {"completed_updates": 1},
        {"error": None},
    ):
        with pytest.raises(ValueError):
            replace(missing.window, **options)


def test_old_plan_and_capture_keys_read_with_current_python_names():
    from localmotion_client import Execution

    saved = {"nsys": {"start_step": 52, "steps": 2}}
    execution = Execution.from_dict(saved)
    assert execution == Execution(profiler={"start_step": 52, "num_steps": 2})
    assert "nsys" not in execution.to_dict()
    assert saved["nsys"]["steps"] == 2
    assert ProfilerWindow.from_dict({"start_step": 52, "steps": 2}) == ProfilerWindow(
        52, 2
    )
    assert ProfilerWindow(52, 2).to_dict()["num_steps"] == 2
