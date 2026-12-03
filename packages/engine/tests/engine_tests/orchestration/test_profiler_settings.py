"""Nsight capture excludes warmup and covers every requested rank/step."""

import pytest

from localmotion.orchestration.capture.settings import ProfilerSettings


def test_capture_launch_scopes_metrics_to_the_rank_device(tmp_path):
    capture = ProfilerSettings(executable="/bin/true", start_step=5)
    command = capture.command(["python", "worker.py"], output=tmp_path / "trace")
    assert command[-2:] == ["python", "worker.py"]
    assert "--capture-range=cudaProfilerApi" in command
    assert "--cuda-flush-interval=60000" in command
    # `stop` and `repeat:1` finalize before the worker releases its host pool.
    assert "--capture-range-end=repeat" in command
    assert "--wait=all" in command
    assert "--gpu-metrics-devices=cuda-visible" in command
    assert list(capture.step_numbers) == [5, 6]
    without = ProfilerSettings(executable="/bin/true", gpu_metrics=False).command(
        [], output=tmp_path / "trace"
    )
    assert not any(part.startswith("--gpu-metrics") for part in without)
    with pytest.raises(FileNotFoundError, match="Nsight Systems executable"):
        ProfilerSettings(executable="/does/not/exist").command(
            [], output=tmp_path / "trace"
        )


@pytest.mark.parametrize("interval", [0, 1750])
def test_service_flush_interval_reaches_collector(interval, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "localmotion.orchestration.capture.nsight.which", lambda _: "/bin/true"
    )
    capture = ProfilerSettings.from_settings(
        {"cuda_flush_interval_ms": interval, "gpu_metrics": False}
    )
    assert capture is not None
    command = capture.command(["worker"], output=tmp_path / "trace")
    assert [arg for arg in command if arg.startswith("--cuda-flush-interval=")] == [
        f"--cuda-flush-interval={interval}"
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"num_steps": 0},
        {"start_step": True},
        {"gpu_metrics_frequency": 0},
        {"cuda_flush_interval_ms": -1},
        {"cuda_flush_interval_ms": True},
        {"cuda_flush_interval_ms": 2.5},
    ],
)
def test_invalid_capture_is_rejected_before_launch(options):
    with pytest.raises(ValueError):
        ProfilerSettings(**options)


def test_multiple_numbered_native_reports_cannot_represent_one_window(tmp_path):
    from localmotion.orchestration.capture.nsight import normalize_report_name

    for number in (1, 2):
        (tmp_path / f"trace.{number}.nsys-rep").write_bytes(b"report")
    with pytest.raises(ValueError, match="single Nsight report"):
        normalize_report_name(tmp_path / "trace.nsys-rep")


@pytest.mark.parametrize("ranks", [0, "0", [True], [-1], [1, 1], [1.5], [65536]])
def test_profiler_rejects_invalid_global_rank_ids(ranks):
    with pytest.raises(ValueError, match="ranks"):
        ProfilerSettings.from_settings({"ranks": ranks})


def test_profiler_validates_global_ids_and_selects_only_local_members():
    profiler = ProfilerSettings.from_settings({"ranks": [15, 0]})
    profiler.validate_world(16)
    assert profiler.selected(range(8)) == (0,)
    assert profiler.selected(range(8, 16)) == (15,)
    with pytest.raises(ValueError, match="world size"):
        profiler.validate_world(8)
