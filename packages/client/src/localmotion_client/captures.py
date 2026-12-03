"""Inspect per-rank capture status without retaining a live training writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._async import CallFuture
from .artifacts import ArtifactHandle
from .protocol.captures import ProfilerManifest, rank_name
from .protocol.requests import identifier

if TYPE_CHECKING:
    from .service import ServiceClient


@dataclass(frozen=True)
class ProfilerCapture:
    """One worker's profiler capture: its status and report.

    Read it with `TrainingClient.profiler_capture` or
    `ServiceClient.get_profiler_capture`. The report finalizes after worker exit.

    Attributes
    ----------
    record : ProfilerManifest
        The capture's record: its ``status``, the ``window`` of updates it
        covers and its ``report``.
    """

    record: ProfilerManifest
    _service: ServiceClient = field(repr=False, compare=False)

    @property
    def report(self) -> ArtifactHandle | None:
        """The native report file, or None when the capture has none.

        A ready capture has one, and a failed capture may keep a partial one.
        """
        return (
            None
            if self.record.report is None
            else self._service.artifact(self.record.report)
        )


def get_profiler_capture(
    service: ServiceClient, run_id: str, *, rank: int
) -> CallFuture[ProfilerCapture]:
    identifier(run_id, "capture run ID")
    rank_name(rank)
    route = f"/v1/runs/{service.session_id}/{run_id}/profiler?rank={rank}"

    def retrieve() -> ProfilerCapture:
        value = service._request("GET", route, ProfilerManifest)
        if (value.session_id, value.run_id, value.rank) != (
            service.session_id,
            run_id,
            rank,
        ):
            raise ValueError("capture reply belongs to another run or rank")
        return ProfilerCapture(value, service)

    return service._work.submit(retrieve)
