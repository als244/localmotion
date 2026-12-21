"""Phase 4 tests: remote worker relay, NodeDaemon training, checkpoints, and faults."""

from __future__ import annotations

import json
import os
import signal
import struct
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import BinaryIO, cast

import numpy as np
import pytest
import torch

from localmotion.orchestration.capture.files import CollectorLimits
from localmotion.orchestration.capture.progress import write_progress
from localmotion.orchestration.capture.settings import ProfilerSettings
from localmotion.orchestration.launch.publication import output_permit_path
from localmotion.orchestration.nodes.exchange import (
    RELAY_SYNC_BIT,
    NodeExchange,
    RelayChannel,
    UploadedFile,
)
from localmotion.orchestration.nodes.protocol import Join
from localmotion.orchestration.nodes.registry import NodeRegistry
from localmotion.orchestration.nodes.transport import NodeTransport
from localmotion.server import (
    Allocation,
    BearerTokens,
    NodeAccess,
    NodeDaemon,
    NodeTokens,
    Server,
)
from localmotion.server.startup.daemon_workers import (
    RelayedStream,
    RemoteCapture,
    _worker_permits,
)
from localmotion.training.worker.channel import read_message, write_message
from localmotion.training.worker.protocol import (
    WorkerCall,
    WorkerScope,
    ticket,
)
from localmotion_client import (
    BatchConfig,
    Datum,
    Execution,
    Memory,
    Model,
    Objective,
    Optimizer,
    Resources,
    ServiceClient,
    Weights,
)
from localmotion_client.buffers import BufferBudget
from localmotion_client.preparation import (
    BuildCandidates,
    MeasurementConfig,
    PlanningOptions,
)
from localmotion_client.protocol.captures import ProfilerWindow
from localmotion_client.protocol.hardware import HardwareDevice, HardwareNode
from localmotion_client.protocol.requests import OperationRequest, RequestIdentity
from localmotion_client.results import TrainingRequestError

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
        "global_batch": BatchConfig(limits={"max_examples": 8}),
        "memory": Memory(device_gib=2, spill_gib=0.0625),
        "operations": {
            "step": ["metrics"],
            "forward_backward": ["metrics"],
            "forward": ["predictions"],
        },
        "build_candidates": BuildCandidates(microbatch_sizes=[4]),
        "planning": PlanningOptions(microbatch_counts=[1, 2]),
        "measurement": MeasurementConfig(
            conditioning_seconds=0.001, measurement_seconds=0.002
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


def test_relay_only_sends_output_permits_owned_by_this_rank(tmp_path: Path) -> None:
    scope = WorkerScope("run", "svc", "worker", 0)
    request = OperationRequest(
        RequestIdentity("r", "run", 1, "w", 1, "svc"), "step", runtime_trace=True
    )
    call = WorkerCall(scope, 1, request, "candidate", False, history_id="train")
    other = replace(call, scope=replace(scope, rank=1))
    expected = []
    for owner in (call, other):
        for kind in ("result", "trace"):
            path = output_permit_path(tmp_path, ticket(owner).output_id(kind))
            path.write_text(kind)
            if owner is call:
                expected.append({"name": path.name, "content": kind})
    assert _worker_permits(tmp_path, call) == expected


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


def test_relay_sequences_reject_conflicting_replays_and_discard_fenced_data():
    relay = RelayChannel()
    relay.push_up(b"reply", sequence=1)
    with pytest.raises(ValueError, match="changed"):
        relay.push_up(b"other reply", sequence=1)
    with pytest.raises(ValueError, match="changed"):
        relay.push_up(b"reply", sequence=1, eof=True)
    with pytest.raises(ValueError, match="out-of-order"):
        relay.push_up(b"", sequence=3, eof=True)
    assert relay.poll_down(sequence=1, timeout=0) == (b"", False)
    relay.write_down(b"execute")
    assert relay.poll_down(sequence=1, timeout=0) == (b"", False)
    assert relay.poll_down(sequence=2, timeout=0) == (b"execute", False)
    with pytest.raises(ValueError, match="out-of-order"):
        relay.poll_down(sequence=1, timeout=0)
    relay.close()
    assert relay.poll_down(sequence=2) == (b"", True)
    with pytest.raises(BrokenPipeError):
        relay.push_up(b"reply", sequence=1)
    with pytest.raises(BrokenPipeError):
        relay.push_up(b"more", sequence=2, eof=True)
    with pytest.raises(BrokenPipeError):
        relay.push_up(b"", sequence=1, eof=True)
    with pytest.raises(BrokenPipeError):
        relay.push_up(b"", sequence=3, eof=True)
    relay.push_up(b"", sequence=2, eof=True)


def test_fenced_relay_rejects_another_eof_after_a_final_payload():
    relay = RelayChannel()
    relay.push_up(b"last reply", sequence=1, eof=True)
    relay.close()
    for sequence in (1, 2):
        with pytest.raises(BrokenPipeError):
            relay.push_up(b"", sequence=sequence, eof=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_remote_daemon_training_checkpoint_trace_and_resume(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Service runs as a controller-only coordinator; all work runs on NodeDaemon.
    server = Server(
        allocation=Allocation.controller(),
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
            plan_html = (
                planned.report().result(30).download(tmp_path / "plan.html").result(30)
            )
            assert '<script id="data"' in plan_html.read_text()

            training = client.create_training_client(
                config=preview.config, resources=preview.resources, plans=planned
            ).result(240)
            batch = _regression_records()

            # 1. Combined step with runtime trace.
            step1 = training.step(batch, runtime_trace=True).result(120)
            assert step1.loss is not None and np.isfinite(step1.loss)
            assert len(step1.traces) == 1
            trace_html = (
                step1.traces[0].download_report(tmp_path / "runtime.html").result(60)
            )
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
            pred_path = (
                fwd.outputs["prediction"].download(tmp_path / "pred.lm").result(60)
            )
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

            # Lose the result after the next step has already been submitted.
            upload = NodeTransport.upload_file
            fail_next = True
            successor_submitted = Event()

            def inject(transport, assignment, scope, slot_id, source, **kwargs):
                nonlocal fail_next
                if slot_id == "result" and fail_next:
                    fail_next = False
                    assert successor_submitted.wait(30)
                    raise OSError("injected result upload failure")
                return upload(transport, assignment, scope, slot_id, source, **kwargs)

            monkeypatch.setattr(NodeTransport, "upload_file", inject)
            fourth = resumed.step(batch)
            try:
                queued = resumed.step(batch)
            finally:
                successor_submitted.set()
            with pytest.raises(
                TrainingRequestError, match="injected result upload"
            ) as error:
                fourth.result(120)
            assert error.value.failure.completed_updates == 4
            assert error.value.failure.state_valid
            assert error.value.failure.execution_effect == "completed"
            with pytest.raises(TrainingRequestError) as dependency:
                queued.result(120)
            assert dependency.value.failure.failed_dependencies == (fourth.request_id,)
            assert dependency.value.failure.execution_effect == "not_started"
            assert resumed.step(batch).result(120).completed_updates == 5
            resumed.close().result(60)
    finally:
        daemon.close()
        daemon_thread.join(timeout=10)
        server.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_remote_daemon_worker_crash_and_recovery(tmp_path: Path) -> None:
    server = Server(
        allocation=Allocation.controller(),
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


@pytest.mark.parametrize(
    ("case", "expected_status", "expect_report"),
    [
        ("ready", "ready", True),
        ("missing_report", "missing", False),
        ("partial_window", "failed", True),
        ("collector_error", "failed", True),
        ("check_error", "failed", False),
        ("no_receipt", "failed", False),
    ],
)
def test_remote_capture_finalize_states(
    tmp_path: Path, case: str, expected_status: str, expect_report: bool
) -> None:
    import hashlib

    settings = ProfilerSettings(start_step=1, num_steps=2, gpu_metrics=False)
    limits = CollectorLimits(
        host_bytes=1 << 20, disk_bytes=128 << 10, max_files=16, finish_seconds=10
    )
    disk = BufferBudget(1 << 20)
    memory = BufferBudget(4 << 20)
    capture = RemoteCapture(
        settings,
        limits,
        artifact_id="nsys." + "a" * 64,
        disk=disk,
        memory=memory,
    )
    with pytest.raises(RuntimeError, match="confirmed termination"):
        capture.outcome()

    window_path = tmp_path / "window.json"
    is_partial = case == "partial_window"
    write_progress(
        window_path,
        ProfilerWindow(
            1,
            2,
            "incomplete" if is_partial else "complete",
            completed_updates=1 if is_partial else 2,
            history_id="h1",
            first_request="req1",
            last_request="req1" if is_partial else "req2",
            error="Worker closed early." if is_partial else None,
        ),
    )
    report_path = tmp_path / "trace.nsys-rep"
    report_bytes = b"remote-nsys-bytes"
    report_path.write_bytes(report_bytes)
    report_sha = hashlib.sha256(report_bytes).hexdigest()

    uploads: dict[str, UploadedFile] = {
        "capture_window": UploadedFile(
            "capture_window",
            "captures/a/window.json",
            window_path,
            window_path.stat().st_size,
            hashlib.sha256(window_path.read_bytes()).hexdigest(),
        )
    }
    if case != "missing_report":
        uploads["capture_report"] = UploadedFile(
            "capture_report",
            "captures/a/trace.nsys-rep",
            report_path,
            len(report_bytes),
            report_sha,
        )

    receipt: dict[str, object] | None
    if case == "no_receipt":
        receipt = None
    else:
        receipt = {
            "stopped": True,
            "capture": {
                "returncode": 1 if case == "collector_error" else 0,
                "check_error": (
                    "collector files exceed their disk envelope"
                    if case == "check_error"
                    else None
                ),
                "window_uploaded": True,
                "report_uploaded": case != "missing_report",
            },
        }

    capture.finalize(receipt, uploads)  # type: ignore[arg-type]
    outcome = capture.outcome()
    assert outcome.status == expected_status
    assert (outcome.report is not None) == expect_report
    if outcome.report is not None:
        with capture.open(outcome.report) as stream:
            assert stream.read() == report_bytes
    capture.close()
    assert disk.used == (0, 0) and memory.used == (0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_remote_daemon_nsys_capture_end_to_end(tmp_path: Path) -> None:
    import sys

    fake_nsys = tmp_path / "fake-nsys"
    fake_nsys.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "output_stem = None\n"
        "worker_start = None\n"
        "for i, arg in enumerate(args):\n"
        "    if arg.startswith('--output='):\n"
        "        output_stem = arg.split('=', 1)[1]\n"
        "        worker_start = i + 1\n"
        "        break\n"
        "while worker_start < len(args) and args[worker_start].startswith('--'):\n"
        "    worker_start += 1\n"
        "worker_cmd = args[worker_start:]\n"
        "fd = int(worker_cmd[worker_cmd.index('--control-fd') + 1])\n"
        "proc = subprocess.run(worker_cmd, pass_fds=(fd,))\n"
        "report_path = pathlib.Path(output_stem + '.1.nsys-rep')\n"
        "report_path.write_bytes(b'daemon-nsys-sentinel')\n"
        "raise SystemExit(proc.returncode)\n"
    )
    fake_nsys.chmod(0o755)

    server = Server(
        allocation=Allocation.controller(),
        service_root=tmp_path / "service",
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        node_authentication=NodeTokens(
            {NODE_TOKEN: NodeAccess("gpu-node-nsys", "lab")}
        ),
    )
    server.start("127.0.0.1", 0)
    host, port = server.address
    endpoint = f"http://{host}:{port}"

    daemon = NodeDaemon(
        endpoint,
        node_id="gpu-node-nsys",
        work_root=tmp_path / "daemon-work",
        token=NODE_TOKEN,
        pool="lab",
        worker_address="127.0.0.1",
        environment=dict(os.environ),
        profiler_executable=str(fake_nsys),
    )
    daemon_thread = Thread(target=daemon.serve, daemon=True)
    daemon_thread.start()
    try:
        deadline = monotonic() + 15
        with ServiceClient(endpoint, token=CLIENT_TOKEN) as client:
            while monotonic() < deadline:
                inv = client.list_hardware().result(5)
                if any(n.id == "gpu-node-nsys" for n in inv.nodes):
                    break
                sleep(0.05)
            else:
                pytest.fail("gpu-node-nsys did not register in time")

            # 1. Plan WITHOUT nsys and export a single self-contained plans.lm.
            settings = _regression_settings()
            planned = client.plan_training(**settings).result(240)
            saved_plans_path = tmp_path / "saved-plans.lm"
            planned.download(saved_plans_path).result(30)

            # 2. Replay on a brand-new server uploading ONLY plans.lm (no
            #    training-config.json) while enabling Nsight capture.
            training = client.create_training_client(
                plans=planned,
                worker_resources=[Resources(node="gpu-node-nsys")],
                execution=Execution(
                    profiler={"start_step": 1, "num_steps": 2, "gpu_metrics": False}
                ),
            ).result(240)
            run_id = training.run_id
            pending = training.profiler_capture(rank=0).result(10)
            assert pending.record.status == "pending" and pending.report is None

            batch = _regression_records()
            r1 = training.step(batch).result(120)
            r2 = training.step(batch).result(120)
            assert r1.completed_updates == 1 and r2.completed_updates == 2
            training.close().result(60)

            final = client.get_profiler_capture(run_id, rank=0).result(10)
            assert final.record.status == "ready"
            assert final.record.window.state == "complete"
            assert final.record.window.completed_updates == 2
            assert final.report is not None
            downloaded = final.report.download(tmp_path / "rank0.nsys-rep").result(10)
            assert downloaded.read_bytes() == b"daemon-nsys-sentinel"
    finally:
        daemon.close()
        daemon_thread.join(timeout=10)
        server.close()

    # 3. Verify fresh single-file upload on a completely separate Server instance.
    server2 = Server(
        allocation=Allocation.controller(),
        service_root=tmp_path / "service-2",
        authentication=BearerTokens({CLIENT_TOKEN: "owner"}),
        node_authentication=NodeTokens(
            {NODE_TOKEN: NodeAccess("gpu-node-nsys", "lab")}
        ),
    )
    server2.start("127.0.0.1", 0)
    host2, port2 = server2.address
    endpoint2 = f"http://{host2}:{port2}"
    daemon2 = NodeDaemon(
        endpoint2,
        node_id="gpu-node-nsys",
        work_root=tmp_path / "daemon-work-2",
        token=NODE_TOKEN,
        pool="lab",
        worker_address="127.0.0.1",
        environment=dict(os.environ),
        profiler_executable=str(fake_nsys),
    )
    daemon2_thread = Thread(target=daemon2.serve, daemon=True)
    daemon2_thread.start()
    try:
        deadline = monotonic() + 15
        with ServiceClient(endpoint2, token=CLIENT_TOKEN) as client2:
            while monotonic() < deadline:
                inv = client2.list_hardware().result(5)
                if any(n.id == "gpu-node-nsys" for n in inv.nodes):
                    break
                sleep(0.05)
            else:
                pytest.fail("gpu-node-nsys did not register on server2")

            uploaded = client2.artifacts.upload(saved_plans_path).result(30)
            training2 = client2.create_training_client(
                plans=uploaded,
                worker_resources=[Resources(node="gpu-node-nsys")],
                execution=Execution(
                    profiler={
                        "start_step": 1,
                        "num_steps": 1,
                        "gpu_metrics": False,
                        "nodes": ["gpu-node-nsys"],
                    }
                ),
            ).result(120)
            r = training2.step(_regression_records()).result(120)
            assert r.completed_updates == 1
            run2_id = training2.run_id
            training2.close().result(60)
            final2 = client2.get_profiler_capture(run2_id, rank=0).result(10)
            assert final2.record.status == "ready"
            assert final2.record.window.completed_updates == 1
    finally:
        daemon2.close()
        daemon2_thread.join(timeout=10)
        server2.close()
