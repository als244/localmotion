"""Outbound authenticated node control; one bounded request per connection."""

from __future__ import annotations

import hashlib
import http.client
import logging
import ssl
from pathlib import Path
from time import monotonic, sleep
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from localmotion_client._records import Record, number
from localmotion_client.protocol.codec import decode
from localmotion_client.protocol.service import (
    CONTROL_MEDIA_TYPE,
    ServiceError,
    bearer_token,
)

from .exchange import CHUNK_BYTES, RELAY_DOWN_CHUNK_BYTES, file_sha256
from .protocol import CODEC, CONTROL_BYTES, Acknowledged, NodeScope
from .registry import NodeUnavailable

_LOG = logging.getLogger(__name__)


class NodeTransport:
    def __init__(
        self,
        endpoint: str,
        token: str,
        *,
        ssl_context: ssl.SSLContext | None = None,
        timeout: float = 15,
    ) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.password
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("node service URL requires an HTTP(S) origin")
        if url.scheme == "http" and url.hostname not in (
            "localhost",
            "127.0.0.1",
            "::1",
        ):
            raise ValueError("remote node control requires HTTPS")
        if ssl_context is not None and (
            ssl_context.verify_mode != ssl.CERT_REQUIRED
            or not ssl_context.check_hostname
        ):
            raise ValueError(
                "node TLS must verify the service certificate and hostname"
            )
        self._url, self._token, self._tls = url, bearer_token(token), ssl_context
        self.timeout = number(timeout, "node HTTP timeout", minimum=0)
        if not self.timeout:
            raise ValueError("node HTTP timeout must be positive")

    def exchange(self, route: str, request: Record) -> Record:
        if route not in ("join", "heartbeat", "poll", "receipt", "leave", "reconcile"):
            raise ValueError("unknown node control route")
        url = self._url
        assert url.hostname is not None
        connection = (
            http.client.HTTPSConnection(
                url.hostname, url.port, timeout=self.timeout, context=self._tls
            )
            if url.scheme == "https"
            else http.client.HTTPConnection(
                url.hostname, url.port, timeout=self.timeout
            )
        )
        try:
            connection.request(
                "POST",
                "/v1/nodes/" + route,
                CODEC.encode(request, max_bytes=CONTROL_BYTES),
                headers={
                    "Authorization": "Bearer " + self._token,
                    "Content-Type": CONTROL_MEDIA_TYPE,
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            length = response.getheader("Content-Length")
            if (
                length is None
                or not length.isdecimal()
                or int(length) > CONTROL_BYTES
                or response.getheader("Content-Type") != CONTROL_MEDIA_TYPE
                or response.getheader("Transfer-Encoding") is not None
            ):
                raise ValueError("node response exceeds its bounded control contract")
            body = response.read(int(length))
            if len(body) != int(length):
                raise OSError("incomplete node control response")
            if response.status != 200:
                error = decode(body, max_bytes=CONTROL_BYTES)
                if response.status in (429, 503):
                    raise TimeoutError("node control is busy")
                if isinstance(error, ServiceError):
                    raise NodeUnavailable(f"node control rejected: {error.code}")
                raise NodeUnavailable("node control rejected")
            return CODEC.decode(body, max_bytes=CONTROL_BYTES)
        finally:
            connection.close()

    def _connect(self, *, timeout: float) -> http.client.HTTPConnection:
        url = self._url
        assert url.hostname is not None
        if url.scheme == "https":
            return http.client.HTTPSConnection(
                url.hostname, url.port, timeout=timeout, context=self._tls
            )
        return http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)

    def download_file(
        self,
        assignment: str,
        scope: NodeScope,
        file_id: str,
        destination: Path,
        *,
        expected_sha256: str,
        max_bytes: int,
        timeout: float = 300,
    ) -> int:
        """Stream a granted assignment file to ``destination`` with SHA-256 check."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect(timeout=timeout)
        tmp = destination.parent / f".download-{uuid4().hex}.tmp"
        try:
            connection.request(
                "GET",
                f"/v1/nodes/assignments/{assignment}/files/{file_id}",
                headers={
                    "Authorization": "Bearer " + self._token,
                    "X-LocalMotion-Membership": scope.membership,
                    "Content-Length": "0",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            if response.status != 200:
                body = response.read(CONTROL_BYTES)
                if response.status in (429, 503):
                    raise TimeoutError("node file download is busy")
                raise NodeUnavailable(
                    f"node file download rejected ({response.status}): "
                    f"{body.decode('utf-8', errors='replace')[:256]}"
                )
            length_header = response.getheader("Content-Length")
            if (
                length_header is None
                or not length_header.isdecimal()
                or int(length_header) > max_bytes
            ):
                raise ValueError("downloaded assignment file exceeds size bound")
            expected_length = int(length_header)
            digest = hashlib.sha256()
            received = 0
            with tmp.open("wb") as out:
                while received < expected_length:
                    chunk = response.read(min(CHUNK_BYTES, expected_length - received))
                    if not chunk:
                        raise OSError("incomplete assignment file download")
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
            if digest.hexdigest() != expected_sha256:
                raise ValueError("downloaded assignment file failed checksum")
            tmp.replace(destination)
            return received
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            connection.close()

    def upload_file(
        self,
        assignment: str,
        scope: NodeScope,
        slot_id: str,
        source: Path,
        *,
        relpath: str,
        timeout: float = 300,
    ) -> tuple[str, int]:
        """Stream ``source`` to the service's assignment upload slot with SHA-256."""
        sha256, size_bytes = file_sha256(source)
        connection = self._connect(timeout=timeout)
        try:
            connection.putrequest(
                "POST", f"/v1/nodes/assignments/{assignment}/uploads/{slot_id}"
            )
            connection.putheader("Authorization", "Bearer " + self._token)
            connection.putheader("X-LocalMotion-Membership", scope.membership)
            connection.putheader("X-LocalMotion-Relpath", relpath)
            connection.putheader("X-LocalMotion-SHA256", sha256)
            connection.putheader("Content-Type", "application/octet-stream")
            connection.putheader("Content-Length", str(size_bytes))
            connection.putheader("Connection", "close")
            connection.endheaders()
            with source.open("rb") as stream:
                while chunk := stream.read(CHUNK_BYTES):
                    connection.send(chunk)
            response = connection.getresponse()
            body = response.read(CONTROL_BYTES)
            if response.status != 200:
                if response.status in (429, 503):
                    raise TimeoutError("node file upload is busy")
                raise NodeUnavailable(
                    f"node file upload rejected ({response.status}): "
                    f"{body.decode('utf-8', errors='replace')[:256]}"
                )
            reply = CODEC.decode(body, max_bytes=CONTROL_BYTES)
            if not isinstance(reply, Acknowledged) or reply.scope != scope:
                raise NodeUnavailable("node file upload acknowledgement mismatch")
            return sha256, size_bytes
        finally:
            connection.close()

    def stream_down(
        self,
        assignment: str,
        scope: NodeScope,
        *,
        sequence: int | None = None,
        timeout: float = 30,
    ) -> tuple[bytes, bool]:
        """Long-poll for the next chunk of controller-to-worker bytes."""
        return self._stream_request(
            assignment, scope, "down", sequence=sequence, timeout=timeout
        )

    def stream_up(
        self,
        assignment: str,
        scope: NodeScope,
        data: bytes,
        *,
        sequence: int | None = None,
        eof: bool = False,
        timeout: float = 60,
    ) -> None:
        """Wait for acknowledgment that the service accepted the worker bytes."""
        self._stream_request(
            assignment,
            scope,
            "up",
            sequence=sequence,
            timeout=timeout,
            data=data,
            eof=eof,
        )

    def _stream_request(
        self,
        assignment: str,
        scope: NodeScope,
        direction: Literal["down", "up"],
        *,
        sequence: int | None,
        timeout: float,
        data: bytes = b"",
        eof: bool = False,
    ) -> tuple[bytes, bool]:
        path = f"/v1/nodes/assignments/{assignment}/stream/{direction}"
        if sequence is not None:
            path += f"/{sequence}"
        headers = {
            "Authorization": "Bearer " + self._token,
            "X-LocalMotion-Membership": scope.membership,
            "Content-Length": str(len(data)),
            "Connection": "close",
        }
        if direction == "up":
            headers["X-LocalMotion-EOF"] = "1" if eof else "0"
            headers["Content-Type"] = "application/octet-stream"
        deadline = monotonic() + timeout
        for attempt in range(3):
            connection = self._connect(timeout=max(0.001, deadline - monotonic()))
            try:
                connection.request(
                    "POST" if direction == "up" else "GET",
                    path,
                    body=data if direction == "up" else None,
                    headers=headers,
                )
                response = connection.getresponse()
                if response.status != 200:
                    error = response.read(CONTROL_BYTES)
                    if response.status in (429, 503):
                        raise TimeoutError("node stream is busy")
                    raise NodeUnavailable(
                        f"node stream {direction} rejected ({response.status}): "
                        f"{error.decode('utf-8', errors='replace')[:256]}"
                    )
                length = response.getheader("Content-Length")
                maximum = CONTROL_BYTES if direction == "up" else RELAY_DOWN_CHUNK_BYTES
                if length is None or not length.isdecimal() or int(length) > maximum:
                    raise ValueError("invalid worker stream response length")
                body = response.read(int(length))
                if len(body) != int(length):
                    raise OSError("incomplete worker stream response")
                if direction == "up":
                    ack = CODEC.decode(body, max_bytes=CONTROL_BYTES)
                    if ack != Acknowledged(scope, len(data)):
                        raise NodeUnavailable("worker stream acknowledgment mismatch")
                return body, response.getheader("X-LocalMotion-EOF") == "1"
            except (OSError, http.client.HTTPException) as error:
                # Only sequenced routes can recover when acceptance is unknown.
                delay = 0.1 * (attempt + 1)
                if (
                    sequence is None
                    or attempt == 2
                    or monotonic() + delay >= deadline
                    or isinstance(error, ssl.SSLCertVerificationError)
                ):
                    raise
                _LOG.warning(
                    "Retrying %s stream for %s at chunk %d after %s",
                    direction,
                    assignment,
                    sequence,
                    type(error).__name__,
                )
            finally:
                connection.close()
            sleep(delay)
        raise AssertionError("stream attempt loop exhausted")
