"""A short-lived authenticated service for scripts on one machine."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from localmotion_client import ServiceClient

from .authentication import BearerTokens
from .deployment import ServerLimits
from .service import Server


@contextmanager
def local_client(
    *,
    service_root: str | Path | None = None,
    model_root: str | Path | None = None,
    cache_root: str | Path | None = None,
    prebuilt: str | Path | None = None,
    workload_packages: Sequence[str] | None = None,
    limits: ServerLimits | None = None,
    session_id: str | None = None,
) -> Iterator[ServiceClient]:
    """Connect to a local training service for the duration of a with block.

    Uses the current machine's allocation, a private credential and an
    available loopback port. Exiting closes the client, then the service
    and any training workers. Download any outputs you want to keep before
    exiting if you use temporary storage.

    Parameters
    ----------
    service_root : str or path, optional
        Keep service records here. By default use a temporary directory
        and remove it on exit.
    model_root : str or path, optional
        Local pretrained model directory.
    cache_root : str or path, optional
        Cache directory passed to the server.
    prebuilt : str or path, optional
        Prepared training bundle to serve.
    workload_packages : sequence of str, optional
        Installed workload packages to enable. Defaults to the server's
        usual discovery.
    limits : ServerLimits, optional
        Resource limits for the service.
    session_id : str, optional
        Reconnect to this session in a persistent service root. By default
        the client creates a new session.

    Yields
    ------
    ServiceClient
        An authenticated connection to the local service.
    """
    with ExitStack() as stack:
        if service_root is None:
            service_root = stack.enter_context(
                TemporaryDirectory(prefix="localmotion-")
            )
        token = token_hex(32)
        server = Server(
            service_root=service_root,
            model_root=model_root,
            cache_root=cache_root,
            prebuilt=prebuilt,
            workload_packages=workload_packages,
            limits=limits,
            authentication=BearerTokens({token: "local"}),
        )
        stack.enter_context(server.start(host="127.0.0.1", port=0))
        host, port = server.address
        with ServiceClient(
            f"http://{host}:{port}", token=token, session_id=session_id
        ) as client:
            yield client
