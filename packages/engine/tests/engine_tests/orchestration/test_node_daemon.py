"""Atomic resource claims, idempotent stop and guarded ownership locks."""

import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from engine_tests.training.test_worker_loop import call
from localmotion.orchestration.launch.admission import (
    AssignedDevice,
    NodeAdmission,
    NodeCapacity,
)
from localmotion.orchestration.nodes.daemon import DaemonAssignments, _stage_worker_file
from localmotion.orchestration.nodes.ownership import NodeOwnership
from localmotion.orchestration.nodes.protocol import Command, NodeScope
from localmotion.training.worker.channel import write_message
from localmotion.training.worker.protocol import WorkerReply, ticket

SCOPE = NodeScope("controller", "membership")


def claims(**options):
    node = NodeAdmission(
        NodeCapacity("node", [AssignedDevice("gpu", "gpu", 100)], 1000)
    )
    return node, DaemonAssignments(node, **options)


def command(sequence=1, assignment="run", operation="claim", payload=None):
    return Command(
        SCOPE,
        sequence,
        assignment,
        operation,
        {"devices": {"gpu": 90}, "host_bytes": 200} if payload is None else payload,
    )


def test_claim_stop_and_close_reject_new_ownership():
    node, owners = claims()
    owners.handle(command())
    assert node.used.claims == 1 and node.used.host_bytes == 200
    with pytest.raises(ValueError):
        owners.handle(command(sequence=2))
    stop = command(sequence=2, operation="stop", payload={})
    assert owners.handle(stop) == owners.handle(stop)
    assert node.used.claims == 0
    with pytest.raises(RuntimeError, match="stopping"):
        owners.handle(command(sequence=3))
    owners.close()
    with pytest.raises(RuntimeError, match="stopping"):
        owners.handle(command(sequence=4, assignment="other"))


def test_partial_claim_failure_has_no_leak():
    node, owners = claims()
    with pytest.raises(ValueError):
        owners.handle(command(payload={"devices": {"gpu": 101}, "host_bytes": 200}))
    assert not owners.active() and node.used.claims == 0
    owners.close()


@pytest.mark.parametrize("truncated", [False, True])
def test_command_eof_leaves_worker_reply_readable(
    tmp_path, monkeypatch, caplog, truncated
):
    # Force the command side to finish first, regardless of thread scheduling.
    frame = io.BytesIO()
    write_message(frame, WorkerReply(ticket(call()), "completed", "completed"))
    reply = frame.getvalue()
    script = f"""
import socket, sys
with socket.socket(fileno=int(sys.argv[1])) as control:
    assert control.recv(1) == b""
    control.sendall({reply[:-1] if truncated else reply!r})
"""
    monkeypatch.setattr(
        "localmotion.orchestration.nodes.daemon.worker_command",
        lambda module, args: [sys.executable, "-c", script, str(args[1])],
    )
    transport = Mock()
    transport.worker_channel.return_value = lambda function: function
    transport.stream_down.return_value = b"", True
    _, owners = claims(work_root=tmp_path, transport=transport)
    owners.handle(command())
    try:
        owners.handle(
            command(
                sequence=2,
                operation="worker",
                payload={"device_id": "gpu", "rank": 0, "world_size": 1},
            )
        )
        worker = owners._workers["run"]
        worker.uplink.join(timeout=5)
        assert not worker.uplink.is_alive()
    finally:
        owners.close()
    assert worker.child.process.returncode == 0
    sent = transport.stream_up.call_args_list
    assert sent[-1].kwargs["eof"]
    assert b"".join(item.args[2] for item in sent) == (b"" if truncated else reply)
    if truncated:
        assert "worker control stream ended mid-frame" in caplog.text
    else:
        assert "relay failed" not in caplog.text


def test_prefetch_is_bounded_and_never_replaces_a_live_worker_input(tmp_path):
    _, owners = claims()
    contents = b"next rank batch"
    key = hashlib.sha256(b"frame").hexdigest()
    digest = hashlib.sha256(contents).hexdigest()
    descriptor = {
        "file_id": "frame",
        "key": key,
        "sha256": digest,
        "size_bytes": len(contents),
    }
    worker = SimpleNamespace(
        worker_root=tmp_path,
        rank=0,
        prefetch_group="r",
        prefetch_bytes=len(contents),
        prefetch_lock=Lock(),
    )
    owners._workers["w"] = worker
    cached, live = tmp_path / "prefetch", tmp_path / "files"
    cached.mkdir()
    live.mkdir()
    (live / key).write_bytes(b"current rank batch")

    def download(
        assignment, scope, file_id, destination, *, expected_sha256, max_bytes
    ):
        assert (assignment, scope, file_id, expected_sha256, max_bytes) == (
            "w",
            SCOPE,
            "frame",
            digest,
            len(contents),
        )
        destination.write_bytes(contents)

    owners._transport = Mock()
    owners._transport.download_file.side_effect = download

    def prefetch(workers):
        return owners.handle(
            command(assignment="w", operation="prefetch", payload={"workers": workers})
        )

    owners._workers["other"] = SimpleNamespace(prefetch_group="other-run")
    with pytest.raises(ValueError, match="ownership"):
        prefetch({"w": [descriptor], "other": [descriptor]})
    with pytest.raises(ValueError, match="size"):
        prefetch({"w": [descriptor, descriptor]})
    owners._transport.download_file.assert_not_called()

    assert prefetch({"w": [descriptor]}) == {"prefetched": True}
    assert (live / key).read_bytes() == b"current rank batch"
    _stage_worker_file(
        owners._transport, "w", SCOPE, descriptor, live, None, prefetched=cached
    )
    assert (live / key).read_bytes() == contents
    assert list(cached.iterdir()) == []
    owners._transport.download_file.assert_called_once()

    # An incomplete cached file falls back to the verified transfer.
    (cached / f"{key}-{digest}").write_bytes(b"x")
    (live / key).unlink()
    _stage_worker_file(
        owners._transport, "w", SCOPE, descriptor, live, None, prefetched=cached
    )
    assert (live / key).read_bytes() == contents
    assert owners._transport.download_file.call_count == 2


def test_failed_child_cleanup_retains_node_daemon_owner_for_retry(
    monkeypatch, tmp_path
):
    node, owners = claims()
    owners.handle(command())
    lease = owners._leases["run"]
    worker = Mock(worker_root=tmp_path / "worker", stop_event=Event(), capture=None)
    worker.worker_root.mkdir()
    owners._workers["run"] = worker
    close = lease.close
    monkeypatch.setattr(
        lease, "close", lambda: (_ for _ in ()).throw(RuntimeError("still live"))
    )
    with pytest.raises(BaseExceptionGroup):
        owners.close()
    assert node.used.claims == 1 and owners.active() == ("run",)
    assert worker.stop_event.is_set() and worker.worker_root.is_dir()
    assert owners._workers["run"] is worker
    monkeypatch.setattr(lease, "close", close)
    owners.close()
    assert node.used.claims == 0 and not owners.active()
    worker.uplink.join.assert_called_once()
    worker.downlink.join.assert_called_once()
    assert not worker.worker_root.exists()


def test_locks_cover_different_work_roots_and_retain_partial_acquisition():
    name = "test-node:" + uuid4().hex
    first, second = NodeOwnership(), NodeOwnership()
    try:
        first.acquire(name)
        with pytest.raises(RuntimeError, match="still own"):
            second.acquire(name)
        first.close()
        second.acquire(name)
    finally:
        first.close()
        second.close()


def test_heartbeat_assignment_snapshot_does_not_wait_on_child_cleanup(monkeypatch):
    _, owners = claims()
    owners.handle(command())
    entered, release = Event(), Event()
    lease = owners._leases["run"]
    close = lease.close

    def blocked_close():
        entered.set()
        assert release.wait(3)
        close()

    monkeypatch.setattr(lease, "close", blocked_close)
    with ThreadPoolExecutor(max_workers=2) as pool:
        stopping = pool.submit(owners.stop, "run")
        try:
            assert entered.wait(1)
            assert pool.submit(owners.active).result(timeout=1) == ("run",)
        finally:
            release.set()
        stopping.result(timeout=1)
    assert not owners.active()
    owners.close()
