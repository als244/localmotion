"""Start a loopback service for the GPUs in the current allocation."""

from contextlib import contextmanager
from dataclasses import replace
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
        ),
    )
    with (
        TemporaryDirectory() as root,
        Server(
            service_root=root,
            authentication=BearerTokens({token: "trainer"}),
            limits=limits,
        ) as server,
    ):
        server.start(port=0)
        url = f"http://127.0.0.1:{server.address[1]}"
        with ServiceClient(url, token=token) as client:
            yield client
