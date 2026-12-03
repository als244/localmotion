"""Connect the training client to the two GPU nodes in this job."""

import json
import os
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from localmotion.server import (
    Allocation,
    BearerTokens,
    NodeAccess,
    NodeDaemon,
    NodeTokens,
    Server,
    ServerLimits,
)
from localmotion_client import ServiceClient


@contextmanager
def job_client():
    """Start a fresh controller on the first host and wait for both daemons."""
    shared = Path(os.environ["LM_JOB_DIR"])
    host = os.environ["LM_JOB_HOST"]
    tokens = {f"node-{i}": token_urlsafe(32) for i in range(2)}
    client_token = token_urlsafe(32)
    limits = ServerLimits()
    limits = replace(
        limits,
        temporary_disk_bytes=192 << 30,
        creation=replace(
            limits.creation,
            preparation_host_bytes=64 << 30,
            preparation_disk_bytes=64 << 30,
            profiler=replace(
                limits.creation.profiler,
                host_bytes=2 << 30,
                disk_bytes=3 << 30,
                finish_seconds=240,
            ),
        ),
    )
    certificate = shared / "ca.crt"
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, os.environ["LM_JOB_KEY"])
    with (
        TemporaryDirectory() as work,
        Server(
            service_root=Path(work),
            allocation=Allocation.controller(),
            limits=limits,
            authentication=BearerTokens({client_token: "trainer"}),
            node_authentication=NodeTokens(
                {token: NodeAccess(node, "della") for node, token in tokens.items()}
            ),
        ) as server,
    ):
        server.start("0.0.0.0", 0, tls=tls)
        url = f"https://{host}:{server.address[1]}"
        for node, token in tokens.items():
            draft = shared / f"{node}.tmp"
            draft.write_text(json.dumps({"url": url, "token": token}))
            draft.replace(shared / node)
        with ServiceClient(
            url,
            token=client_token,
            ssl_context=ssl.create_default_context(cafile=certificate),
        ) as client:
            deadline = monotonic() + 180
            while monotonic() < deadline:
                inventory = client.list_hardware().result()
                if {n.id: len(n.devices) for n in inventory.nodes} == dict.fromkeys(
                    tokens, 8
                ):
                    print(inventory.summary(), flush=True)
                    yield client
                    # Keep the controller available while both daemons leave.
                    (shared / "stop").touch()
                    deadline = monotonic() + 30
                    while client.list_hardware().result().nodes:
                        if monotonic() >= deadline:
                            raise TimeoutError(
                                "GPU daemons did not leave the controller"
                            )
                        sleep(0.25)
                    return
                sleep(1)
            raise TimeoutError(
                f"Waiting for two eight-GPU nodes: {inventory.summary()}"
            )


def serve_node():
    shared = Path(os.environ["LM_JOB_DIR"])
    node = "node-" + os.environ["SLURM_NODEID"]
    grant = shared / node
    deadline = monotonic() + 180
    while not grant.exists():
        if monotonic() >= deadline:
            raise TimeoutError(
                f"Waiting for the controller to start on {os.environ['LM_JOB_HOST']}"
            )
        sleep(1)
    access = json.loads(grant.read_text())
    with TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=1) as runner:
        daemon = NodeDaemon(
            access["url"],
            node_id=node,
            token=access["token"],
            pool="della",
            work_root=work,
            worker_address=socket.getfqdn(),
            ssl_context=ssl.create_default_context(cafile=shared / "ca.crt"),
        )
        serving = runner.submit(daemon.serve)
        while not serving.done():
            if (shared / "stop").exists():
                daemon.close()
                break
            sleep(0.25)
        serving.result()


if __name__ == "__main__":
    serve_node()
