"""Phase 3 tests: NodeExchange, assignment streaming routes, and DaemonPhases."""

from __future__ import annotations

import hashlib
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest

from localmotion.orchestration.launch.admission import (
    AssignedDevice,
    NodeAdmission,
    NodeCapacity,
)
from localmotion.orchestration.nodes.authentication import NodeAccess, NodeTokens
from localmotion.orchestration.nodes.daemon import DaemonAssignments, NodeDaemon
from localmotion.orchestration.nodes.exchange import NodeExchange, file_sha256
from localmotion.orchestration.nodes.protocol import Command, NodeScope
from localmotion.orchestration.nodes.registry import NodeUnavailable
from localmotion.orchestration.nodes.transport import NodeTransport
from localmotion.server import Allocation, BearerTokens, Server
from localmotion.server.startup.daemon_execution import OrderedCommander
from localmotion_client import ServiceClient

CLIENT_TOKEN = "client-secret-" + "a" * 32
NODE_TOKEN = "node-secret-" + "b" * 32


def test_node_exchange_path_safety_and_envelopes(tmp_path: Path) -> None:
    ex = NodeExchange()
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    ex.open_assignment(
        "n1",
        "asgn1",
        upload_root=upload_root,
        max_upload_bytes=1024,
        max_upload_files=2,
    )
    src = tmp_path / "input.bin"
    src.write_bytes(b"hello-world")
    grant = ex.grant_path("n1", "asgn1", "f0", src)
    assert grant.size_bytes == 11
    assert ex.get_grant("n1", "asgn1", "f0") == grant

    # Reject path traversal and disallowed prefixes.
    for bad in ("../escape.lmp", "/etc/passwd", "arbitrary/file.lmp", "programs/../x"):
        with pytest.raises(ValueError):
            ex.prepare_upload("n1", "asgn1", "s0", relpath=bad, content_length=10)

    # Reject exceeding byte bound.
    with pytest.raises(ValueError, match="bytes exceed"):
        ex.prepare_upload(
            "n1", "asgn1", "s0", relpath="programs/a.lmp", content_length=2048
        )

    tmp, final = ex.prepare_upload(
        "n1", "asgn1", "s0", relpath="programs/a.lmp", content_length=100
    )
    assert final.is_relative_to(upload_root)
    tmp.write_bytes(b"x" * 100)
    tmp.replace(final)
    ex.record_upload(
        "n1",
        "asgn1",
        "s0",
        relpath="programs/a.lmp",
        path=final,
        size_bytes=100,
        sha256="0" * 64,
    )
    assert "s0" in ex.uploads("n1", "asgn1")
    ex.close_assignment("n1", "asgn1")
    with pytest.raises(KeyError):
        ex.get_grant("n1", "asgn1", "f0")


def test_daemon_assignments_claim_rendezvous_port_and_job_cleanup(
    tmp_path: Path,
) -> None:
    capacity = NodeCapacity(
        node_id="n1",
        devices=(AssignedDevice("g0", "0", 16 << 30, "RTX 5090"),),
        host_bytes=32 << 30,
        cpu_count=4,
        driver="570.0",
    )
    admission = NodeAdmission(capacity)
    assignments = DaemonAssignments(admission, work_root=tmp_path)
    scope = NodeScope("ctrl1", "mem1")
    try:
        rec = assignments.handle(
            Command(
                scope,
                1,
                "a1",
                "claim",
                {
                    "devices": {"g0": 1 << 30},
                    "host_bytes": 1 << 20,
                    "reserve_rendezvous_port": True,
                },
            )
        )
        assert rec["claimed"] is True
        port = rec["rendezvous_port"]
        assert isinstance(port, int) and 0 < port < 65536
        job_dir = tmp_path / "jobs" / "job123"
        job_dir.mkdir(parents=True)
        (job_dir / "marker").write_text("ok")
        assignments.handle(Command(scope, 2, "a1", "stop", {"cleanup_job": "job123"}))
        assert not job_dir.exists()
    finally:
        assignments.close()
        admission.close()


def test_loopback_node_file_download_and_upload_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cap = NodeCapacity(
        node_id="remote-1",
        devices=(AssignedDevice("gpu-0", "0", 16 << 30, "TestGPU"),),
        host_bytes=32 << 30,
        cpu_count=4,
        driver="570.0",
    )
    monkeypatch.setattr(
        "localmotion.orchestration.nodes.daemon.discover_capacity",
        lambda **kwargs: fake_cap,
    )
    local_cap = NodeCapacity(
        node_id="service-host",
        devices=(),
        host_bytes=32 << 30,
        cpu_count=4,
        driver=None,
    )
    monkeypatch.setattr(
        "localmotion.server.allocation.discover_capacity",
        lambda **kwargs: local_cap,
    )
    server = Server(
        allocation=Allocation(pool="lab", environment={}),
        service_root=tmp_path / "service",
        workload_packages=(),
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        node_authentication=NodeTokens({NODE_TOKEN: NodeAccess("remote-1", "lab")}),
    )
    server.start("127.0.0.1", 0)
    host, port = server.address
    endpoint = f"http://{host}:{port}"
    daemon = NodeDaemon(
        endpoint,
        node_id="remote-1",
        work_root=tmp_path / "daemon",
        token=NODE_TOKEN,
        pool="lab",
        workload_packages=(),
        worker_address="127.0.0.1",
        environment={},
    )
    thread = Thread(target=daemon.serve, daemon=True)
    thread.start()
    try:
        # Wait for daemon registration.
        deadline = monotonic() + 10
        with ServiceClient(endpoint, token=CLIENT_TOKEN) as client:
            while monotonic() < deadline:
                inv = client.list_hardware().result(5)
                if any(n.id == "remote-1" for n in inv.nodes):
                    break
                sleep(0.05)
            else:
                pytest.fail("remote-1 did not register in time")

        assert server._nodes is not None and server._node_exchange is not None
        commander = OrderedCommander(server._nodes)
        rec = commander.execute(
            "remote-1",
            "asgn-xfer",
            "claim",
            {"devices": {"gpu-0": 1 << 30}, "host_bytes": 1 << 20},
            timeout=10,
        )
        assert rec.error is None
        scope = server._nodes.verify_assignment(
            "remote-1", rec.scope.membership, "asgn-xfer"
        )
        upload_root = tmp_path / "server-stage"
        upload_root.mkdir()
        server._node_exchange.open_assignment(
            "remote-1",
            "asgn-xfer",
            upload_root=upload_root,
            max_upload_bytes=1 << 20,
            max_upload_files=8,
        )
        # Test download via NodeTransport.
        src = tmp_path / "bundle.lmp"
        src.write_bytes(b"payload-bytes-12345" * 100)
        sha, size = file_sha256(src)
        server._node_exchange.grant_path(
            "remote-1", "asgn-xfer", "f1", src, sha256=sha, size_bytes=size
        )
        transport = NodeTransport(endpoint, NODE_TOKEN)
        dest = tmp_path / "downloaded.lmp"
        got = transport.download_file(
            "asgn-xfer", scope, "f1", dest, expected_sha256=sha, max_bytes=size
        )
        assert got == size and dest.read_bytes() == src.read_bytes()

        # Checksum mismatch rejected.
        with pytest.raises(ValueError, match="checksum"):
            transport.download_file(
                "asgn-xfer",
                scope,
                "f1",
                tmp_path / "bad.lmp",
                expected_sha256="f" * 64,
                max_bytes=size,
            )

        # Test upload via NodeTransport.
        out_src = tmp_path / "rank0.lmp"
        out_src.write_bytes(b"program-artifact" * 200)
        up_sha, up_size = transport.upload_file(
            "asgn-xfer", scope, "u1", out_src, relpath="programs/rank0.lmp"
        )
        assert up_sha == hashlib.sha256(out_src.read_bytes()).hexdigest()
        assert up_size == out_src.stat().st_size
        assert (upload_root / "programs/rank0.lmp").read_bytes() == out_src.read_bytes()

        # Wrong membership rejected.
        bad_scope = NodeScope(scope.controller, "wrong-membership")
        with pytest.raises(NodeUnavailable):
            transport.upload_file(
                "asgn-xfer", bad_scope, "u2", out_src, relpath="programs/bad.lmp"
            )

        stop_rec = commander.execute("remote-1", "asgn-xfer", "stop", {}, timeout=10)
        assert stop_rec.error is None
    finally:
        daemon.close()
        thread.join(timeout=5)
        server.close()
