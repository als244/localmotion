"""Best-effort delivery of one immutable frame to a node-local row reader."""

import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def row_address(root: Path, rank: int) -> Iterator[str]:
    # The private grant directory can be longer than sockaddr_un.sun_path.
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        yield f"/proc/self/fd/{fd}/rows-{rank}.sock"
    finally:
        os.close(fd)


def offer_rows(root: Path, rank: int, path: Path, digest: str) -> None:
    """Borrow a sealed input by descriptor. No paths or commands cross the socket."""
    if not (root / f"rows-{rank}.sock").exists():
        return
    try:
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
            row_address(root, rank) as address,
            path.open("rb") as frame,
        ):
            sender.setblocking(False)
            sender.connect(address)
            socket.send_fds(sender, [digest.encode("ascii")], [frame.fileno()])
    except OSError:
        # A full queue, closed worker or cancelled frame only loses overlap.
        # The ordinary delivery and digest validation still run.
        return
