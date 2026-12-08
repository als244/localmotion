"""Start a fresh LocalMotion service on the GPUs assigned to this Slurm step."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory

from localmotion.server import BearerTokens, Server, ServerLimits
from localmotion_client import ServiceClient


@contextmanager
def local_client():
    token = token_urlsafe(32)
    limits = ServerLimits()
    limits = replace(
        limits,
        temporary_disk_bytes=192 << 30,
        creation=replace(
            limits.creation,
            preparation_host_bytes=64 << 30,
            preparation_disk_bytes=64 << 30,
            profiler=replace(
                limits.creation.profiler,
                host_bytes=2 << 30,
                disk_bytes=3 << 30,
                finish_seconds=240,
            ),
        ),
    )
    with (
        TemporaryDirectory() as work,
        Server(
            service_root=Path(work) / "service",
            authentication=BearerTokens({token: "trainer"}),
            limits=limits,
        ) as server,
    ):
        server.start(port=0)
        with ServiceClient(
            f"http://127.0.0.1:{server.address[1]}", token=token
        ) as client:
            yield client
