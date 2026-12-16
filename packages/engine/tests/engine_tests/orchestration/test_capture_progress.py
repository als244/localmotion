"""Private capture progress is bounded metadata, independent of a native report."""

import pytest

from localmotion.orchestration.capture.progress import read_progress, write_progress
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion_client.protocol.captures import WINDOW_BYTES, ProfilerWindow
from localmotion_client.protocol.codec import ProtocolError


def test_progress_replacement_is_bounded_and_rejects_changed_nonregular_input(tmp_path):
    path = tmp_path / "window.json"
    pending = ProfilerWindow(2, 2)
    write_progress(path, pending)
    assert read_progress(path) == pending and path.stat().st_size < WINDOW_BYTES
    complete = ProfilerWindow(2, 2, "complete", 2, "history", "first", "last")
    write_progress(path, complete)
    assert read_progress(path) == complete and tuple(tmp_path.iterdir()) == (path,)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        read_progress(link)
    path.write_bytes(b"x" * (WINDOW_BYTES + 1))
    with pytest.raises(ProtocolError, match="exceeds"):
        read_progress(path)


def test_service_capture_settings_preserve_defaults_and_reject_remote_paths():
    assert ProfilerSettings.from_settings(None) is None
    assert ProfilerSettings.from_settings({}) == ProfilerSettings()
    assert ProfilerSettings.from_settings(
        {"num_steps": 3, "gpu_metrics": False}
    ) == ProfilerSettings(num_steps=3, gpu_metrics=False)
    assert ProfilerSettings.from_settings({"nvml_nvlink": True}) == ProfilerSettings(
        nvml_nvlink=True
    )
    for settings in (
        {"executable": "arbitrary-command"},
        {"output_dir": "/unowned/path"},
        {"start_step": 0},
        {"num_steps": [1]},
        {"gpu_metrics": 1},
        {"nvml_nvlink": 1},
        {"gpu_metrics_frequency": 200001},
    ):
        with pytest.raises((TypeError, ValueError)):
            ProfilerSettings.from_settings(settings)
