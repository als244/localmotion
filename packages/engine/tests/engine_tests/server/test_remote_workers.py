"""Phase 4 tests: remote worker relay, NodeDaemon training, checkpoints, and faults."""

from __future__ import annotations

import json
import os
import signal
import struct
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import BinaryIO, cast

import numpy as np
import pytest
import torch

from localmotion.orchestration.nodes.authentication import NodeAccess, NodeTokens
from localmotion.orchestration.nodes.daemon import NodeDaemon
from localmotion.orchestration.nodes.exchange import (
    RELAY_SYNC_BIT,
    NodeExchange,
)
from localmotion.orchestration.nodes.protocol import Join
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.server import Allocation, BearerTokens, Server
from localmotion.server.startup.daemon_workers import RelayedStream
from localmotion.training.worker.channel import read_message, write_message
from localmotion.training.worker.protocol import (
    WorkerCall,
    WorkerScope,
)
from localmotion_client import (
    BatchConfig,
    Datum,
    Memory,
    Model,
    Objective,
    Optimizer,
    Preparation,
    ServiceClient,
    Weights,
)
from localmotion_client.preparation import (
    BuildCandidates,
    PlanningOptions,
    ProfilingConfig,
)
from localmotion_client.protocol.hardware import HardwareDevice, HardwareNode
from localmotion_client.protocol.requests import OperationRequest, RequestIdentity

CLIENT_TOKEN = "client-secret-" + "c" * 32
NODE_TOKEN = "node-secret-" + "d" * 32
_PREFIX = struct.Struct("!I")


def _regression_records(*, targets: bool = True) -> list[Datum]:
    inputs = np.linspace(-0.7, 0.9, 5 * 16, dtype=np.float32).reshape(5, 16)
    target_vals = np.linspace(0.8, -0.6, 5 * 8, dtype=np.float32).reshape(5, 8)
    weights = np.array([1, -0.25, 0, 0.75, 0.5], dtype=np.float32) / 40
    valid = np.array([True, True, True, False, True])
    return [
        Datum(
            {"value": value},
            {
                "targets": target_vals[i],
                "weights": float(weights[i]),
                "valid": bool(valid[i]),
            }
            if targets
            else {},
        )
        for i, value in enumerate(inputs)
    ]


def _regression_settings() -> dict[str, object]:
    return {
        "model": Model("regression", initialize=Weights.random(seed=0)),
        "objective": Objective("weighted_squared_error"),
        "optimizer": Optimizer(
            "adamw",
            precision={
                "gradient_dtype": "float32",
                "opt_state_dtype": "float32",
                "master_dtype": "float32",
            },
        ),
        "batch": BatchConfig(limits={"max_examples": 8}),
        "memory": Memory(device_gib=2, spill_gib=0.0625),
        "operations": {
            "step": ["metrics"],
            "forward_backward": ["metrics"],
            "forward": ["predictions"],
        },
        "prepare": Preparation(
            candidates=BuildCandidates(microbatch_sizes=[4]),
            planning=PlanningOptions(microbatch_counts=[1, 2]),
            profiling=ProfilingConfig(
                conditioning_seconds=0.001, measurement_seconds=0.002
            ),
        ),
    }


def test_node_exchange_prefix_roots_and_slot_reuse(tmp_path: Path) -> None:
    ex = NodeExchange()
    upload_root = tmp_path / "root"
    outputs_root = tmp_path / "outputs-xyz"
    upload_root.mkdir()
    outputs_root.mkdir()
    ex.open_assignment(
        "n1",
        "asgn1",
        upload_root=upload_root,
        prefix_roots={"outputs/": outputs_root},
        max_upload_bytes=1024,
        max_upload_files=2,
    )
    # Repeated uploads reusing slot_id="result" must stay O(1) in files and bytes.
    for i in range(20):
        name = f"{i:064x}.data"
        tmp, final = ex.prepare_upload(
            "n1",
            "asgn1",
            "result",
            relpath=f"outputs/{name}",
            content_length=512,
        )
        assert final == (outputs_root / name).resolve()
        tmp.write_bytes(b"a" * 512)
        tmp.replace(final)
        ex.record_upload(
            "n1",
            "asgn1",
            "result",
            relpath=f"outputs/{name}",
            path=final,
            size_bytes=512,
            sha256="1" * 64,
        )
    assert len(ex.uploads("n1", "asgn1")) == 1
    with pytest.raises(ValueError):
        ex.prepare_upload(
            "n1", "asgn1", "result", relpath="outputs/../escape", content_length=10
        )


def test_relay_channel_and_relayed_stream_framing_and_fencing() -> None:
    now = [100.0]
    ex = NodeExchange()
    registry = NodeRegistry(
        "ctrl1",
        heartbeat_seconds=1.0,
        lease_seconds=3.0,
        clock=lambda: now[0],
        on_fence=ex.fence_node,
    )
    hw = HardwareNode(
        id="n1",
        pool="lab",
        host_capacity_bytes=8 << 30,
        host_available_bytes=8 << 30,
        devices=(
            HardwareDevice(
                id="g0",
                index=0,
                gpu_type="TestGPU",
                capacity_bytes=8 << 30,
                available=True,
            ),
        ),
    )
    registry.join(NodeAccess("n1", "lab"), Join("inc1", hw, ()))
    ex.open_assignment("n1", "a1")
    relay = ex.open_relay("n1", "a1")

    sync_calls: list[WorkerCall] = []

    def on_call(call: WorkerCall) -> dict[str, object]:
        sync_calls.append(call)
        return {
            "files": [],
            "permits": [{"name": "0" * 64 + ".permit", "content": "{}"}],
        }

    stream = RelayedStream(
        relay, registry=registry, startup_timeout=0.3, on_worker_call=on_call
    )
    scope = WorkerScope("run1", "ctrl1", "w1", 0)
    call = WorkerCall(
        scope=scope,
        invocation=1,
        request=OperationRequest(
            RequestIdentity("req1", "run1", 1, "writer1", 1, "ctrl1"),
            "close",
        ),
        candidate=None,
        accumulate_gradients=False,
    )
    write_message(cast(BinaryIO, stream), call)
    assert len(sync_calls) == 1

    # Downlink must contain the RELAY_SYNC_BIT frame immediately before WorkerCall.
    raw, eof = relay.poll_down(timeout=1.0)
    assert not eof
    (hdr,) = _PREFIX.unpack(raw[:4])
    assert hdr & RELAY_SYNC_BIT
    sync_len = hdr & ~RELAY_SYNC_BIT
    sync_obj = json.loads(raw[4 : 4 + sync_len])
    assert sync_obj["permits"][0]["name"] == "0" * 64 + ".permit"
    rest = raw[4 + sync_len :]
    (call_len,) = _PREFIX.unpack(rest[:4])
    assert len(rest) == 4 + call_len

    # Uplink round-trip via read_message and readinto.
    relay.push_up(rest)
    decoded = read_message(cast(BinaryIO, stream))
    assert decoded == call

    # Startup timeout fires before clear_startup_deadline().
    with pytest.raises(TimeoutError, match="startup timed out"):
        stream.read(4)

    stream.clear_startup_deadline()

    # Advancing clock past lease_seconds triggers expire_stale -> on_fence -> EOF.
    now[0] = 200.0
    assert stream.read(4) == b""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_remote_daemon_training_checkpoint_trace_and_resume(
    tmp_path: Path,
) -> None:
    # Service host has 0 local GPUs so all work runs through the NodeDaemon.
    service_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    server = Server(
        allocation=Allocation(pool="lab", environment=service_env),
        service_root=tmp_path / "service",
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        node_authentication=NodeTokens({NODE_TOKEN: NodeAccess("gpu-node-1", "lab")}),
    )
    server.start("127.0.0.1", 0)
    host, port = server.address
    endpoint = f"http://{host}:{port}"

    daemon_ckpts = tmp_path / "daemon-ckpts"
    daemon = NodeDaemon(
        endpoint,
        node_id="gpu-node-1",
        work_root=tmp_path / "daemon-work",
        token=NODE_TOKEN,
        pool="lab",
        worker_address="127.0.0.1",
        environment=dict(os.environ),
        checkpoint_root=daemon_ckpts,
    )
    daemon_thread = Thread(target=daemon.serve, daemon=True)
    daemon_thread.start()
    try:
        deadline = monotonic() + 15
        with ServiceClient(endpoint, token=CLIENT_TOKEN) as client:
            while monotonic() < deadline:
                inv = client.list_hardware().result(5)
                if any(n.id == "gpu-node-1" for n in inv.nodes):
                    break
                sleep(0.05)
            else:
                pytest.fail("gpu-node-1 did not register in time")

            settings = _regression_settings()
            preview = client.describe_training(**settings).result(30)
            assert preview.hardware[0].node == "gpu-node-1"

            planned = client.plan_training(
                config=preview.config, resources=preview.resources
            ).result(240)
            plan_html = planned.report().result(30).download(
                tmp_path / "plan.html"
            ).result(30)
            assert '<script id="data"' in plan_html.read_text()

            training = client.create_training_client(
                config=preview.config, resources=preview.resources, plans=planned
            ).result(240)
            batch = _regression_records()

            # 1. Combined step with runtime trace.
            step1 = training.step(batch, runtime_trace=True).result(120)
            assert step1.loss is not None and np.isfinite(step1.loss)
            assert len(step1.traces) == 1
            trace_html = step1.traces[0].download_report(
                tmp_path / "runtime.html"
            ).result(60)
            assert trace_html.stat().st_size > 0

            # 2. Split forward_backward + optim_step.
            fb1 = training.forward_backward(batch[:2]).result(120)
            fb2 = training.forward_backward(batch[2:]).result(120)
            assert fb1.loss is not None and fb2.loss is not None
            opt = training.optim_step().result(120)
            assert opt.completed_updates == 2

            # 3. Forward-only predictions.
            fwd = training.forward(_regression_records(targets=False)).result(120)
            assert fwd.loss is None and "prediction" in fwd.outputs
            pred_path = fwd.outputs["prediction"].download(
                tmp_path / "pred.lmp"
            ).result(60)
            assert pred_path.stat().st_size > 0

            # 4. Save checkpoint -> verify D6 local cache on daemon + download.
            ckpt = training.save_checkpoint(name="after-2").result(120)
            assert list(daemon_ckpts.glob("*.shard")), "D6 daemon shard cache missing"
            ckpt_dir = ckpt.download(tmp_path / "ckpt-download").result(60)
            assert (ckpt_dir / "manifest.json").is_file()

            training.close().result(60)

            # 5. Resume from saved checkpoint in a brand-new remote run.
            resumed = client.create_training_client(
                plans=planned,
                resources=preview.resources,
                checkpoint=ckpt,
            ).result(240)
            step3 = resumed.step(batch).result(120)
            assert step3.completed_updates == 3
            assert step3.loss is not None and np.isfinite(step3.loss)
            resumed.close().result(60)
    finally:
        daemon.close()
        daemon_thread.join(timeout=10)
        server.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_remote_daemon_worker_crash_and_recovery(tmp_path: Path) -> None:
    service_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    server = Server(
        allocation=Allocation(pool="lab", environment=service_env),
        service_root=tmp_path / "service",
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        node_authentication=NodeTokens(
            {NODE_TOKEN: NodeAccess("gpu-node-fault", "lab")}
        ),
    )
    server.start("127.0.0.1", 0)
    host, port = server.address
    endpoint = f"http://{host}:{port}"

    daemon = NodeDaemon(
        endpoint,
        node_id="gpu-node-fault",
        work_root=tmp_path / "daemon-work",
        token=NODE_TOKEN,
        pool="lab",
        worker_address="127.0.0.1",
        environment=dict(os.environ),
    )
    daemon_thread = Thread(target=daemon.serve, daemon=True)
    daemon_thread.start()
    try:
        deadline = monotonic() + 15
        with ServiceClient(endpoint, token=CLIENT_TOKEN) as client:
            while monotonic() < deadline:
                inv = client.list_hardware().result(5)
                if any(n.id == "gpu-node-fault" for n in inv.nodes):
                    break
                sleep(0.05)
            else:
                pytest.fail("gpu-node-fault did not register in time")

            settings = _regression_settings()
            preview = client.describe_training(**settings).result(30)
            planned = client.plan_training(
                config=preview.config, resources=preview.resources
            ).result(240)
            training = client.create_training_client(
                config=preview.config, resources=preview.resources, plans=planned
            ).result(240)
            batch = _regression_records()
            r1 = training.step(batch).result(120)
            assert r1.completed_updates == 1

            # Kill the remote bootstrap.py worker process abruptly with SIGKILL.
            assert daemon._assignments is not None
            workers = list(daemon._assignments._workers.values())
            assert len(workers) == 1
            guard_pid = workers[0].child.process.pid
            proc_children = Path(f"/proc/{guard_pid}/task/{guard_pid}/children")
            child_pids = [int(p) for p in proc_children.read_text().split()]
            assert child_pids
            for pid in child_pids:
                os.kill(pid, signal.SIGKILL)
            sleep(0.2)

            with pytest.raises((RuntimeError, OSError, TimeoutError)):
                training.step(batch).result(30)

            # Close/retire the failed run cleanly, freeing GPU claim on daemon.
            training.close().result(30)
            deadline = monotonic() + 15
            while monotonic() < deadline:
                inv = client.list_hardware().result(5)
                node = next(n for n in inv.nodes if n.id == "gpu-node-fault")
                if all(d.available for d in node.devices):
                    break
                sleep(0.05)
            else:
                pytest.fail("GPU claim was not released after worker crash")

            # A subsequent run succeeds cleanly on the same daemon.
            recovered = client.create_training_client(
                config=preview.config, resources=preview.resources, plans=planned
            ).result(240)
            r2 = recovered.step(batch).result(120)
            assert r2.completed_updates == 1
            recovered.close().result(60)
    finally:
        daemon.close()
        daemon_thread.join(timeout=10)
        server.close()
