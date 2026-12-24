"""Best-effort delivery of the first immutable frames to a local row reader."""

import os
import socket
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def row_address(root: Path, rank: int) -> Iterator[str]:
    # The private grant directory can be longer than sockaddr_un.sun_path.
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        yield f"/proc/self/fd/{fd}/rows-{rank}.sock"
    finally:
        os.close(fd)


MAX_FRAMES = 2


def offer_rows(root: Path, rank: int, frames: Sequence[tuple[Path, str]]) -> None:
    """Keep the frame order and digests together in one descriptor message."""
    if not frames or not (root / f"rows-{rank}.sock").exists():
        return
    try:
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
            row_address(root, rank) as address,
            ExitStack() as stack,
        ):
            selected = frames[:MAX_FRAMES]
            files = [stack.enter_context(path.open("rb")) for path, _ in selected]
            sender.setblocking(False)
            sender.connect(address)
            socket.send_fds(
                sender,
                [digest.encode("ascii") for _, digest in selected],
                [f.fileno() for f in files],
            )
    except OSError:
        # A full queue, closed worker or cancelled frame only loses overlap.
        # The ordinary delivery and digest validation still run.
        return
