"""Actual HTTP registration, bounded long polling and independent liveness."""

import http.client
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, Thread, current_thread
from time import monotonic, sleep

import pytest

from engine_tests.orchestration.test_node_registry import ACCESS, TOKEN, join_request
from localmotion.orchestration.nodes.authentication import NodeTokens
from localmotion.orchestration.nodes.exchange import NodeExchange
from localmotion.orchestration.nodes.membership import Membership
from localmotion.orchestration.nodes.protocol import HTTP_BYTES, Heartbeat
from localmotion.orchestration.nodes.registry import NodeRegistry, NodeUnavailable
from localmotion.orchestration.nodes.transport import NodeTransport
from localmotion.server.authentication import BearerTokens
from localmotion.server.http import HTTP_SCRATCH_BYTES, HTTPService
from localmotion_client.buffers import BufferBudget
from localmotion_client.transport.http import HTTPTransport, RemoteError

CLIENT_TOKEN = "client-test-" + "b" * 32


@contextmanager
def endpoint(*, lease_seconds=0.5):
    registry = NodeRegistry(
        "server", heartbeat_seconds=0.05, lease_seconds=lease_seconds, poll_seconds=0.4
    )
    memory = BufferBudget(HTTP_SCRATCH_BYTES, 1)
    connections = BufferBudget(HTTP_BYTES * 6, 6)
    server = HTTPService(
        ("127.0.0.1", 0),
        incarnation="server",
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        runs=lambda _: nullcontext(),
        artifacts=lambda _: nullcontext(),
        memory=memory,
        connections=connections,
        nodes=registry,
        node_exchange=NodeExchange(),
        node_authentication=NodeTokens({TOKEN: ACCESS}),
        hardware=registry.inventory,
        request_timeout=3,
    )
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    assert server.request_queue_size >= connections.max_requests
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield registry, server, url
    finally:
        registry.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert memory.used == connections.used == (0, 0)


def test_node_credentials_have_no_client_privileges_and_client_cannot_join():
    with endpoint() as (_, _, url):
        with pytest.raises(NodeUnavailable, match="not_authorized"):
            NodeTransport(url, CLIENT_TOKEN).exchange("join", join_request())
        transport = HTTPTransport(
            url, token=TOKEN, memory=BufferBudget(HTTP_SCRATCH_BYTES, 1)
        )
        with pytest.raises(RemoteError):
            transport.request("GET", "/v1/info")
        joined = NodeTransport(url, TOKEN).exchange("join", join_request())
        assert joined.scope.controller == "server"


def test_node_reuses_membership_and_independent_rank_connections(tmp_path, monkeypatch):
    with endpoint(lease_seconds=10) as (registry, server, url):
        connections = []
        connect = http.client.HTTPConnection.connect

        def count(connection):
            connect(connection)
            connections.append(connection)

        monkeypatch.setattr(http.client.HTTPConnection, "connect", count)
        node = NodeTransport(url, TOKEN)
        try:
            join = join_request()
            scope = node.exchange("join", join).scope
            assert node.exchange("join", join).scope == scope
            assert len(connections) == 1
            registry.submit(
                "worker", "a", "claim", {"devices": {"gpu": 1}, "host_bytes": 1}
            )
            exchange = server.node_exchange
            exchange.open_assignment(
                "worker",
                "a",
                upload_root=tmp_path,
                max_upload_bytes=64,
                max_upload_files=1,
            )
            relay = exchange.open_relay("worker", "a")
            source = tmp_path / "scalar"
            source.write_bytes(b"loss")
            with node.worker_channel("a", "up"):
                for sequence in (1, 2):
                    node.upload_file(
                        "a", scope, "result", source, relpath="outputs/loss"
                    )
                    node.stream_up("a", scope, b"done", sequence=sequence)
                    assert relay.read_up(4) == b"done"
                    relay.write_down(b"next")
                    assert node.stream_down("a", scope, sequence=sequence) == (
                        b"next",
                        False,
                    )
                    assert len(connections) == 3
        finally:
            node.close()
        assert all(connection.sock is None for connection in connections)


def test_idle_connection_can_expire_between_operations():
    with endpoint(lease_seconds=10) as (_, server, url):
        server.request_timeout = 0.15
        node = NodeTransport(url, TOKEN)
        try:
            request = join_request()
            scope = node.exchange("join", request).scope
            deadline = monotonic() + 2
            while server.connections.used != (0, 0) and monotonic() < deadline:
                sleep(0.01)
            assert server.connections.used == (0, 0)
            assert node.exchange("join", request).scope == scope
        finally:
            node.close()


@pytest.mark.parametrize("direction", ["up", "down"])
def test_lost_relay_response_delivers_each_update_and_reply_once(
    monkeypatch, direction
):
    with endpoint(lease_seconds=10) as (registry, server, url):
        node = NodeTransport(url, TOKEN)
        scope = node.exchange("join", join_request()).scope
        registry.submit(
            "worker", "a", "claim", {"devices": {"gpu": 1}, "host_bytes": 1}
        )
        server.node_exchange.open_assignment("worker", "a")
        relay = server.node_exchange.open_relay("worker", "a")
        relay.write_down(b"execute update")
        original = http.client.HTTPConnection.getresponse
        attempts = 0

        def lose_first_response(connection):
            nonlocal attempts
            attempts += 1
            response = original(connection)
            if attempts == 1:
                assert response.status == 200
                response.read()
                response.close()
                if direction == "up":
                    assert relay.read_up(100, timeout=1) == b"update completed"
                else:
                    relay.write_down(b"next update")
                    relay.close_down()
                raise ConnectionResetError("response lost after delivery")
            return response

        with monkeypatch.context() as patch:
            patch.setattr(
                http.client.HTTPConnection, "getresponse", lose_first_response
            )
            if direction == "up":
                node.stream_up("a", scope, b"update completed", sequence=1)
            else:
                assert node.stream_down("a", scope, sequence=1) == (
                    b"execute update",
                    False,
                )
        assert attempts == 2
        if direction == "up":
            node.stream_up("a", scope, b"next result", sequence=2, eof=True)
            assert relay.read_up(100, timeout=1) == b"next result"
            assert relay.read_up(100, timeout=1) == b""
        else:
            assert node.stream_down("a", scope, sequence=2) == (b"next update", True)


@pytest.mark.parametrize("eof_already_delivered", [False, True])
def test_empty_worker_eof_can_cross_controller_close(caplog, eof_already_delivered):
    with endpoint(lease_seconds=10) as (registry, server, url):
        node = NodeTransport(url, TOKEN)
        try:
            scope = node.exchange("join", join_request()).scope
            registry.submit(
                "worker", "a", "claim", {"devices": {"gpu": 1}, "host_bytes": 1}
            )
            server.node_exchange.open_assignment("worker", "a")
            relay = server.node_exchange.open_relay("worker", "a")
            node.stream_up("a", scope, b"closed", sequence=1)
            assert relay.read_up(6, timeout=1) == b"closed"
            if eof_already_delivered:
                node.stream_up("a", scope, b"", sequence=2, eof=True)
            relay.close()
            node.stream_up("a", scope, b"", sequence=2, eof=True)
            assert relay.read_up(1, timeout=1) == b""
            assert "Retrying up stream" not in caplog.text
        finally:
            node.close()


def test_lost_receipt_ack_is_deduplicated():
    class InterruptedTransport(NodeTransport):
        lost = False

        def exchange(self, route, request):
            result = super().exchange(route, request)
            if route == "receipt" and not self.lost:
                self.lost = True
                raise OSError("reply lost after acceptance")
            return result

    with (
        endpoint() as (registry, server, url),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        membership = Membership(InterruptedTransport(url, TOKEN))
        joined, cleaned = Event(), Event()
        executed = []

        def handle(command):
            executed.append(command.sequence)
            return {"ok": True}

        future = pool.submit(
            membership.run,
            join_request(),
            handle=handle,
            cleanup=cleaned.set,
            assignments=lambda: (),
            joined=lambda _: joined.set(),
        )
        try:
            assert joined.wait(2)
            for index in range(40):
                command = registry.submit(
                    "worker",
                    "run",
                    "claim" if index == 0 else "worker",
                    {"devices": {"gpu": 90}} if index == 0 else {},
                )
                assert registry.wait("worker", command, timeout=2).error is None
                registry.retire("worker", command)
            assert executed == list(range(1, 41))
            assert server.memory.used == (0, 0)
            client = HTTPTransport(
                url, token=CLIENT_TOKEN, memory=BufferBudget(HTTP_SCRATCH_BYTES, 1)
            )
            assert client.request("GET", "/v1/hardware").value.nodes[0].id == "worker"
        finally:
            membership.stop.set()
        future.result(timeout=3)
        assert cleaned.is_set() and not registry.inventory().nodes


def test_long_command_renews_membership_and_stop_has_independent_lane():
    with endpoint() as (registry, _, url), ThreadPoolExecutor(max_workers=1) as pool:
        membership = Membership(NodeTransport(url, TOKEN), max_commands=2)
        joined, running, released = Event(), Event(), Event()

        def handle(command):
            if command.operation == "claim":
                running.set()
                assert released.wait(3)
            elif command.operation == "stop":
                released.set()
            return {}

        future = pool.submit(
            membership.run,
            join_request(),
            handle=handle,
            cleanup=released.set,
            assignments=lambda: (),
            joined=lambda _: joined.set(),
        )
        try:
            assert joined.wait(2)
            claim = registry.submit("worker", "run", "claim", {"devices": {"gpu": 90}})
            assert running.wait(1)
            sleep(0.8)  # Longer than a full lease, with work still blocked.
            assert registry.inventory().nodes
            stop = registry.submit("worker", "run", "stop")
            assert registry.wait("worker", stop, timeout=1).error is None
            assert registry.wait("worker", claim, timeout=1).error is None
        finally:
            membership.stop.set()
        future.result(timeout=3)


@pytest.mark.parametrize("lane", ["node-lease-watchdog", "node-heartbeat"])
def test_requested_stop_between_background_checks(lane):
    polling, cleaned = Event(), Event()

    class StopOnWake(Event):
        def wait(self, timeout=None):
            stopped = super().wait(timeout)
            if not stopped and current_thread().name == lane:
                assert polling.wait(3)
                self.set()
            return stopped

    class PollUntilCleanup(NodeTransport):
        def exchange(self, route, request):
            if route == "poll":
                polling.set()
                assert cleaned.wait(3)
            return super().exchange(route, request)

    with endpoint() as (registry, _, url):
        membership = Membership(PollUntilCleanup(url, TOKEN))
        membership.stop = StopOnWake()
        membership.run(
            join_request(),
            handle=lambda _: {},
            cleanup=cleaned.set,
            assignments=lambda: (),
            joined=lambda _: None,
        )
        assert cleaned.is_set() and not registry.inventory().nodes


def test_late_heartbeat_reply_cannot_extend_expired_local_authority():
    class Delayed(NodeTransport):
        def exchange(self, route, request):
            result = super().exchange(route, request)
            if isinstance(request, Heartbeat):
                sleep(0.65)
            return result

    with endpoint() as (registry, _, url):
        cleaned = Event()
        membership = Membership(Delayed(url, TOKEN))
        with pytest.raises(NodeUnavailable):
            membership.run(
                join_request(),
                handle=lambda _: {},
                cleanup=cleaned.set,
                assignments=lambda: (),
                joined=lambda _: None,
            )
        assert cleaned.is_set()
        assert not registry.inventory().nodes


def test_remote_control_requires_verified_tls():
    import ssl

    with pytest.raises(ValueError, match="HTTPS"):
        NodeTransport("http://worker.example.org", TOKEN)
    with pytest.raises(ValueError, match="verify"):
        NodeTransport(
            "https://worker.example.org",
            TOKEN,
            ssl_context=ssl._create_unverified_context(),
        )


def test_lost_join_ack_retries_same_membership_and_cleans_up():
    class InterruptedJoin(NodeTransport):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scopes = []

        def exchange(self, route, request):
            result = super().exchange(route, request)
            if route == "join":
                self.scopes.append(result.scope)
                if len(self.scopes) == 1:
                    raise OSError("lost first join acknowledgement")
            return result

    with endpoint() as (registry, _, url):
        transport = InterruptedJoin(url, TOKEN)
        membership = Membership(transport)
        cleaned = Event()
        with pytest.raises(NodeUnavailable, match="stopping"):
            membership.run(
                join_request(),
                handle=lambda _: {},
                cleanup=cleaned.set,
                assignments=lambda: (),
                joined=lambda _: membership.stop.set(),
            )
        assert len(transport.scopes) == 2
        assert transport.scopes[0] == transport.scopes[1]
        assert cleaned.is_set() and not registry.inventory().nodes


def test_node_daemon_restart_reconciles_a_join_that_never_returned(
    tmp_path, monkeypatch
):
    import json
    from uuid import uuid4

    from localmotion.orchestration.launch.admission import (
        AssignedDevice,
        NodeCapacity,
    )
    from localmotion.orchestration.nodes import daemon as daemon_module
    from localmotion.orchestration.nodes.daemon import NodeDaemon

    capacity = NodeCapacity(
        "worker", (AssignedDevice("test-" + uuid4().hex, "0", 100),), 1000
    )
    monkeypatch.setattr(daemon_module, "discover_capacity", lambda **_: capacity)
    with endpoint() as (registry, _, url), ThreadPoolExecutor(max_workers=1) as pool:
        first = NodeDaemon(
            url, node_id="worker", pool="lab", work_root=tmp_path, token=TOKEN
        )
        exchange = first._membership.transport.exchange

        def lost(route, request):
            response = exchange(route, request)
            if route == "join":
                raise OSError("all join acknowledgements lost")
            return response

        monkeypatch.setattr(first._membership.transport, "exchange", lost)
        with pytest.raises(OSError, match="all join"):
            first.serve()
        journal = json.loads((tmp_path / "membership.json").read_text())
        assert journal["scope"] is None and registry.inventory().nodes
        second = NodeDaemon(
            url, node_id="worker", pool="lab", work_root=tmp_path, token=TOKEN
        )
        joined = Event()
        persist = second._joined

        def recorded(value):
            persist(value)
            joined.set()

        monkeypatch.setattr(second, "_joined", recorded)
        future = pool.submit(second.serve)
        try:
            assert joined.wait(3)
            assert registry.inventory().nodes[0].id == "worker"
            recovered = json.loads((tmp_path / "membership.json").read_text())
            assert recovered["scope"] is not None
            assert recovered["incarnation"] != journal["incarnation"]
        finally:
            second.close()
        future.result(timeout=3)
        assert not registry.inventory().nodes
