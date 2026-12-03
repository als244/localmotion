"""Node-daemon-only routes on the service listener; never use client owner authority."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from localmotion.orchestration.nodes.exchange import CHUNK_BYTES
from localmotion.orchestration.nodes.protocol import (
    CODEC,
    CONTROL_BYTES,
    Acknowledged,
    Heartbeat,
    Join,
    Leave,
    Poll,
    Receipt,
    Reconcile,
)
from localmotion_client._records import Record
from localmotion_client.protocol.codec import ProtocolError
from localmotion_client.protocol.service import CONTROL_MEDIA_TYPE

if TYPE_CHECKING:
    from localmotion.server.http import _Body, _Handler


def _dispatch_assignment(
    handler: _Handler, node_id: str, parts: tuple[str, ...], body: _Body
) -> None:
    registry = handler.server.nodes
    exchange = handler.server.node_exchange
    if registry is None or exchange is None:
        raise KeyError("node file exchange is unavailable")
    membership = handler.headers.get("X-LocalMotion-Membership") or ""
    if not membership:
        raise PermissionError("missing node membership header")
    # parts: ("assignments", <assignment>, "files", <file_id>)
    #     or ("assignments", <assignment>, "uploads", <slot_id>)
    #     or ("assignments", <assignment>, "stream", "down" | "up")
    sequence = None
    if len(parts) == 5 and parts[2] == "stream":
        raw = parts[4]
        if not (
            0 < len(raw) <= 19 and raw.isascii() and raw.isdecimal() and int(raw) > 0
        ):
            raise ProtocolError("invalid worker stream sequence")
        sequence = int(raw)
        parts = parts[:4]
    if len(parts) != 4:
        raise KeyError("unknown node assignment route")
    _, assignment, kind, item_id = parts
    scope = registry.verify_assignment(node_id, membership, assignment)
    if kind == "stream":
        relay = exchange.get_relay(node_id, assignment)
        if item_id == "down" and handler.command == "GET":
            if body.length:
                raise ProtocolError("stream poll has no body")
            chunk, eof = relay.poll_down(sequence=sequence, timeout=10.0)
            handler.send_response(200)
            handler.send_header("Content-Type", "application/octet-stream")
            handler.send_header("Content-Length", str(len(chunk)))
            handler.send_header("X-LocalMotion-EOF", "1" if eof else "0")
            handler.send_header("Connection", handler.response_connection(200))
            handler.end_headers()
            if chunk:
                handler.wfile.write(chunk)
            return
        if item_id == "up" and handler.command == "POST":
            if body.length > (4 << 20):
                raise ProtocolError("stream uplink chunk exceeds 4 MiB bound")
            eof = handler.headers.get("X-LocalMotion-EOF") == "1"
            buf = bytearray(body.length)
            view = memoryview(buf)
            offset = 0
            while offset < body.length:
                count = body.readinto(view[offset:])
                if not count:
                    raise OSError("incomplete stream uplink body")
                offset += count
            relay.push_up(bytes(buf), sequence=sequence, eof=eof)
            handler._reply(
                Acknowledged(scope, len(buf)), codec=CODEC, max_bytes=CONTROL_BYTES
            )
            return
        raise ProtocolError("invalid node stream direction or method")
    if kind == "files" and handler.command == "GET":
        if body.length:
            raise ProtocolError("file download has no body")
        grant = exchange.get_grant(node_id, assignment, item_id)
        handler.send_response(200)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Length", str(grant.size_bytes))
        handler.send_header("X-LocalMotion-SHA256", grant.sha256)
        handler.send_header("Connection", handler.response_connection(200))
        handler.end_headers()
        with grant.open_stream() as stream:
            remaining = grant.size_bytes
            while remaining > 0:
                chunk = stream.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    raise OSError("granted file ended before declared length")
                handler.wfile.write(chunk)
                remaining -= len(chunk)
        return
    if kind == "uploads" and handler.command == "POST":
        relpath = handler.headers.get("X-LocalMotion-Relpath") or ""
        expected_sha = handler.headers.get("X-LocalMotion-SHA256") or ""
        if len(expected_sha) != 64:
            raise ProtocolError("upload requires a 64-character hex SHA-256")
        tmp, final = exchange.prepare_upload(
            node_id,
            assignment,
            item_id,
            relpath=relpath,
            content_length=body.length,
        )
        digest = hashlib.sha256()
        written = 0
        try:
            with tmp.open("wb") as out:
                buf = bytearray(min(body.remaining, CHUNK_BYTES))
                view = memoryview(buf)
                while body.remaining > 0:
                    count = body.readinto(view[: min(CHUNK_BYTES, body.remaining)])
                    if not count:
                        raise OSError("incomplete assignment upload body")
                    out.write(view[:count])
                    digest.update(view[:count])
                    written += count
            if digest.hexdigest() != expected_sha:
                raise ProtocolError("assignment upload failed checksum verification")
            tmp.replace(final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        exchange.record_upload(
            node_id,
            assignment,
            item_id,
            relpath=relpath,
            path=final,
            size_bytes=written,
            sha256=expected_sha,
        )
        handler._reply(
            Acknowledged(scope, written), codec=CODEC, max_bytes=CONTROL_BYTES
        )
        return
    raise ProtocolError("invalid node assignment exchange method or route")


def dispatch(handler: _Handler, parts: tuple[str, ...], body: _Body) -> None:
    registry, authentication = handler.server.nodes, handler.server.node_authentication
    if registry is None or authentication is None:
        raise KeyError("node membership is unavailable")
    access = authentication.authorize(handler.headers.get_all("Authorization") or ())
    if parts and parts[0] == "assignments":
        _dispatch_assignment(handler, access.node_id, parts, body)
        return
    if (
        handler.command != "POST"
        or handler.headers.get("Content-Type") != CONTROL_MEDIA_TYPE
    ):
        raise ProtocolError("node control requires POST with the control media type")
    request = body.record(codec=CODEC, max_bytes=CONTROL_BYTES)
    response: Record
    if parts == ("join",) and isinstance(request, Join):
        response = registry.join(access, request)
    elif parts == ("heartbeat",) and isinstance(request, Heartbeat):
        response = registry.heartbeat(access.node_id, request)
    elif parts == ("poll",) and isinstance(request, Poll):
        response = registry.poll(access.node_id, request)
    elif parts == ("receipt",) and isinstance(request, Receipt):
        response = registry.complete(access.node_id, request)
    elif parts == ("leave",) and isinstance(request, Leave):
        response = registry.leave(access.node_id, request)
    elif parts == ("reconcile",) and isinstance(request, Reconcile):
        response = registry.reconcile(access.node_id, request)
    else:
        raise ProtocolError("node record does not match its route")
    handler._reply(response, codec=CODEC, max_bytes=CONTROL_BYTES)
