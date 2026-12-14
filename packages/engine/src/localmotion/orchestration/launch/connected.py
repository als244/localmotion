"""Node-daemon-owned child control sockets, separate from bounded process logs."""

import os
import socket
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from socket import SHUT_RDWR, SHUT_WR, socketpair
from tempfile import TemporaryDirectory
from threading import RLock
from typing import BinaryIO, Self, cast

from localmotion_client._records import number

from .supervision import OwnedProcess

# Leave space in a Unix socket address for a provider's subdirectory and socket.
_SOCKET_TMPDIR_BYTES = 64


@contextmanager
def _launch_fd(endpoint: socket.socket, wrapped: bool) -> Iterator[int]:
    if not wrapped:
        yield endpoint.fileno()
        return
    # A collector may retain every inherited fd after its worker dies. Pass
    # the control endpoint in a message only the worker will receive.
    sender, receiver = socketpair()
    with sender, receiver:
        socket.send_fds(sender, [b"\0"], [endpoint.fileno()])
        yield receiver.fileno()


def worker_control_socket(fd: int, *, wrapped: bool) -> socket.socket:
    """Open the private control endpoint in the actual worker process."""
    inherited = socket.socket(fileno=fd)
    if not wrapped:
        return inherited
    with inherited:
        _, descriptors, _, _ = socket.recv_fds(inherited, 1, 1)
    if len(descriptors) != 1:
        raise ValueError("missing worker control descriptor")
    control = socket.socket(fileno=descriptors[0])
    control.set_inheritable(False)
    return control


class ConnectedProcess:
    """Pass one private socket descriptor to a trusted installed child command.

    ``command(fd)`` is node daemon code, not a request-supplied callable/executable. The
    child owns that descriptor; no listener, TCP port or authentication token is
    exposed. Node daemons use authenticated connections between hosts separately.
    """

    def __init__(
        self,
        command: Callable[[int], Sequence[str]],
        *,
        environment: Mapping[str, str],
        directory: Path,
        cwd: Path,
        log_limit_bytes: int = 64 << 20,
        startup_timeout: float = 120,
        shutdown_grace_seconds: float = 5,
        guard_fds: Sequence[int] | None = None,
        wrapped: bool = False,
    ) -> None:
        if number(startup_timeout, "worker startup timeout", minimum=0) == 0:
            raise ValueError("worker startup timeout must be positive")
        self._shutdown_grace = number(
            shutdown_grace_seconds, "worker shutdown grace", minimum=0
        )
        self._socket, child = socketpair()
        self.closed = False
        self._lock = RLock()
        self._ready = False
        self._short_tmp: TemporaryDirectory[str] | None = None
        try:
            self._socket.settimeout(startup_timeout)
            self.stream = cast(BinaryIO, self._socket.makefile("rwb", buffering=0))
            try:
                if tmpdir := environment.get("TMPDIR"):
                    target = (cwd / tmpdir).absolute()
                    if (
                        len(os.fsencode(target)) > _SOCKET_TMPDIR_BYTES
                        and target.is_dir()
                    ):
                        # Keep all files on the assigned filesystem. Peer workers
                        # can use this short name for the life of the child.
                        self._short_tmp = TemporaryDirectory(prefix="lm-", dir="/tmp")
                        alias = Path(self._short_tmp.name) / "tmp"
                        alias.symlink_to(target, target_is_directory=True)
                        environment = {**environment, "TMPDIR": str(alias)}
                with _launch_fd(child, wrapped) as descriptor:
                    self.process = OwnedProcess(
                        command(descriptor),
                        environment=environment,
                        directory=directory,
                        cwd=cwd,
                        log_limit_bytes=log_limit_bytes,
                        pass_fds=(descriptor,),
                        guard_fds=guard_fds,
                    )
            except BaseException:
                self.stream.close()
                raise
        except BaseException:
            self._socket.close()
            if self._short_tmp is not None:
                self._short_tmp.cleanup()
            raise
        finally:
            # Only the child may retain its socket end after spawn; otherwise
            # process death could leave a parent-owned end hiding EOF forever.
            child.close()

    def ready(self) -> None:
        """Remove only the startup deadline after the caller verifies readiness."""
        with self._lock:
            if self.closed or self._ready or self.stream.closed:
                raise RuntimeError("worker channel is closed or already ready")
            self._socket.settimeout(None)
            self._ready = True

    def close_input(self) -> None:
        """Send command EOF while keeping the worker's replies readable."""
        with self._lock:
            if not self.stream.closed:
                self._socket.shutdown(SHUT_WR)

    def disconnect(self) -> None:
        """Close private I/O while retaining ownership of the running process."""
        with self._lock:
            # Shutdown wakes blocked peer/local reads before waiting for the child.
            with suppress(OSError):
                self._socket.shutdown(SHUT_RDWR)
            try:
                self.stream.close()
            finally:
                self._socket.close()

    def close(
        self, *, grace_seconds: float | None = None, terminate_seconds: float = 2
    ) -> None:
        """Use the launcher's bounded finalization allowance unless overridden."""
        with self._lock:
            if not self.closed:
                try:
                    self.disconnect()
                finally:
                    self.process.close(
                        grace_seconds=self._shutdown_grace
                        if grace_seconds is None
                        else grace_seconds,
                        terminate_seconds=terminate_seconds,
                    )
                if self._short_tmp is not None:
                    self._short_tmp.cleanup()
                self.closed = True

    def __enter__(self) -> Self:
        if self.closed:
            raise RuntimeError("connected child is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
