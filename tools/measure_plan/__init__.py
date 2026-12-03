"""Measure saved training Plans through the public Executor."""

__all__ = ["Context", "ProfilerSettings", "run"]


def __getattr__(name):
    if name == "ProfilerSettings":
        from localmotion.orchestration.capture.settings import ProfilerSettings

        return ProfilerSettings
    if name in {"Context", "run"}:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
