"""Replay comes from actual forward calls surviving the cut and the compiler."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from localmotion.build.compilation import compile_task
from localmotion.diagnostics.recompute import BackwardWork, RecordWork, active
from localmotion.measurement.recompute import WorkSample
from localmotion.pytorch.capture.aot import capture_graph_pair
from localmotion.pytorch.capture.artifacts import GraphArtifact
from localmotion.pytorch.capture.serialized_graph import SerializedFxGraph
from localmotion.pytorch.capture.source import replay_of, set_replay
from localmotion.pytorch.executable import restore_executable


def test_markers_are_local_coalesced_and_disarmed_even_after_exceptions():
    times = iter([2, 4, 8, 11])
    recorder = RecordWork(lambda: next(times))
    assert active.get() is None
    assert recorder.resolve(int, 10) is None
    with recorder.capture():
        mark = active.get()
        mark("backward")
        mark("recompute")
        mark("recompute")
        with pytest.raises(RuntimeError), RecordWork(int).capture():
            assert active.get() != mark
            raise RuntimeError
        assert active.get() == mark
        mark("mixed")
        mark("unknown")
        assert recorder.resolve(int, 10) is None
        mark("backward")
    assert active.get() is None
    assert recorder.resolve(int, 10) == BackwardWork(
        10, ((2, 4, "recompute"), (4, 8, "mixed"), (8, 10, "unknown"))
    )


@pytest.mark.parametrize(
    "intervals",
    [
        ((0, 2, "save"),),
        ((2, 2, "mixed"),),
        ((1, 6, "unknown"), (5, 7, "mixed")),
        ((1, 11, "recompute"),),
    ],
)
def test_invalid_device_intervals_are_rejected(intervals):
    with pytest.raises(ValueError, match="invalid backward interval"):
        BackwardWork(10, intervals)


def _network(x, w1, w2):
    return torch.sin(x @ w1) @ w2


def _pair(device, budget=0.0):
    with FakeTensorMode():
        args = tuple(
            torch.randn(512, 512, device=device, requires_grad=True) for _ in range(3)
        )
        return capture_graph_pair(
            make_fx(_network)(*args),
            args,
            original_output=_network(*args),
            memory_budget=budget,
        )


def test_distinct_primal_and_derivative_matmuls_survive_serialization():
    backward = _pair("cpu").backward
    restored = SerializedFxGraph.capture(backward.graph_module).restore()
    matmuls = [
        node
        for node in restored.graph.nodes
        if node.target is torch.ops.aten.mm.default
    ]
    phases = [replay_of(node) for node in matmuls]
    assert phases.count(True) == 1
    assert phases.count(False) == 4


@pytest.mark.cuda
def test_packaged_backward_times_replay_without_changing_gradients():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA events")
    pair = _pair("cuda")
    # With no intermediate retained, the saved values are just the inputs.
    inputs = [
        torch.randn(512, 512, device="cuda", requires_grad=True) for _ in range(3)
    ]
    dy = torch.randn_like(inputs[0])
    expected = torch.autograd.grad(_network(*inputs), inputs, dy)
    with torch.no_grad():
        forward = restore_executable(compile_task(pair.forward).payload)
        _, *saved = forward(*inputs)
        backward = restore_executable(compile_task(pair.backward).payload)
        plain = backward(*saved, dy)
        sample = WorkSample()
        sample.observe(backward, *saved, dy)
        traced = sample.observe(backward, *saved, dy)
        torch.cuda.synchronize()
        work = sample.resolve()
        assert active.get() is None
        assert work is not None
        assert [kind for _, _, kind in work.intervals] == ["recompute", "mixed"]
        torch.testing.assert_close(tuple(traced), tuple(plain), rtol=0, atol=0)
        torch.testing.assert_close(tuple(traced), expected, rtol=2e-4, atol=2e-4)


def test_opposite_replay_labels_cannot_share_a_compiled_task(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALMOTION_BUILD_CACHE_DIR", str(tmp_path / "built"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    args = (torch.randn(2, 2), torch.randn(2, 2))
    graph = make_fx(torch.mm)(*args)
    call = next(n for n in graph.graph.nodes if n.op == "call_function")
    identities = set()
    for replay in (True, False, True):
        set_replay(call, replay)
        artifact = GraphArtifact.capture(
            kind="backward", graph_module=graph, example_inputs=args
        )
        identities.add(artifact.compatibility_digest)
        phases = []
        execute = restore_executable(compile_task(artifact).payload)
        token = active.set(phases.append)
        try:
            execute(*args)
        finally:
            active.reset(token)
        assert phases == (["recompute", "backward"] if replay else ["backward"])
    assert len(identities) == 2
