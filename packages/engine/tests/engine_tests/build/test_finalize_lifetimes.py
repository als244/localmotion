"""Kernel finalization retains only tensors required by its current task."""

import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from localmotion.artifacts._values import digest
from localmotion.artifacts.program import TaskDefinition
from localmotion.build import finalize
from localmotion.measurement import session
from localmotion.schema import TASK_FORM_KEY


@pytest.mark.parametrize("phase", ["finalize", "measure"])
def test_forward_only_roots_are_dead_when_backward_preparation_starts(
    monkeypatch, phase
):
    @dataclass(frozen=True)
    class Program:
        executables: dict = field(
            default_factory=lambda: {"forward": b"f", "backward": b"b"}
        )
        bindings: dict = field(default_factory=lambda: {"operator_dependencies": {}})
        task_definitions: tuple = (
            TaskDefinition("forward", "f" * 64),
            TaskDefinition("backward", "b" * 64),
        )
        operator_binaries: dict = field(default_factory=dict)

    references = {}
    cache_reclaims = []

    class Forward:
        def __call__(self, unused, needed):
            result, saved = unused.sin(), needed.cos()
            references.update(
                unused_input=weakref.ref(unused),
                needed_input=weakref.ref(needed),
                unused_output=weakref.ref(result),
                needed_output=weakref.ref(saved),
            )
            return result, saved

        def serialize(self):
            return b"f"

    class Backward:
        def __call__(self, needed, saved):
            assert references["unused_input"]() is None
            assert references["unused_output"]() is None
            assert references["needed_input"]() is needed
            assert references["needed_output"]() is saved
            return (needed + saved,)

        def serialize(self):
            return b"b"

    class Controls:
        def __init__(self, *args):
            pass

        def prepare(self, *args, **kwargs):
            return torch.randn(7), torch.randn(5)

    def slot(name, index):
        return {"object_id": name, "leaf_index": index}

    forward = {
        TASK_FORM_KEY: "forward",
        "inputs": (slot("unused", 0), slot("needed", 1)),
        "outputs": (slot("result", 0), slot("saved", 1)),
    }
    backward = {
        TASK_FORM_KEY: "backward",
        "inputs": (slot("needed", 0), slot("saved", 1)),
    }
    monkeypatch.setattr(
        finalize,
        "stage_jobs",
        lambda *args: ({"forward": forward, "backward": backward},),
    )
    monkeypatch.setattr(finalize, "ControlInputs", Controls)
    monkeypatch.setattr(
        finalize,
        "measurement_labels",
        lambda program: {"forward": "forward", "backward": "backward"},
    )

    def prepare(*args, slots, values, **kwargs):
        return tuple(values[s["object_id"]] for s in slots)

    monkeypatch.setattr(finalize, "prepare_inputs", prepare)
    monkeypatch.setattr(
        finalize,
        "restore_executable",
        lambda payload, **kwargs: Forward() if payload == b"f" else Backward(),
    )
    monkeypatch.setattr(finalize, "capture_choices", lambda: nullcontext({}))
    monkeypatch.setattr(finalize, "capture_kernels", lambda: nullcontext({}))
    monkeypatch.setattr(finalize, "freeze_kernels", lambda *args: {})
    monkeypatch.setattr(
        finalize, "resolve_output_devices", lambda program, *args: program
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: cache_reclaims.append(bool(references))
    )
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    if phase == "finalize":
        built = finalize._finalize_tasks(Program(), torch.device("cpu"))
        for definition in built.task_definitions:
            identity = built.bindings["finalized_tasks"][definition.measurement_key]
            assert digest(identity) == definition.compatibility_digest
            assert identity["task"] == definition.measurement_key[0] * 64
            assert identity["inductor_kernels"] == {}
            assert identity["output_devices"] == (
                ("cpu", "cpu") if definition.measurement_key == "forward" else ("cpu",)
            )
    else:
        monkeypatch.setattr(session, "prepare_inputs", prepare)
        monkeypatch.setattr(torch.cuda, "stream", lambda *args: nullcontext())
        functions = {"forward": Forward(), "backward": Backward()}
        instance = SimpleNamespace(
            program=Program(),
            device=torch.device("cpu"),
            measurements=SimpleNamespace(tasks={}),
            controls=Controls(),
            inputs={},
            streams={"forward": SimpleNamespace(synchronize=lambda: None)},
            function=lambda key: functions[key],
            _replay_control=lambda *args: pytest.fail("no control producer expected"),
            measure=lambda key, arguments: functions[key](*arguments),
        )
        session.MeasurementSession.pair(
            instance, {"forward": forward, "backward": backward}
        )
    assert all(reference() is None for reference in references.values())
    assert cache_reclaims == ([False] if phase == "finalize" else [False, True])


@pytest.mark.cuda
def test_deferred_finalization_marks_program_and_blocks_measurement_until_finalized():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from localmotion import build_step, measure_computation
    from localmotion.build.finalize import finalize_tasks, is_finalized

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    x = torch.randn(4, 8)

    unfinalized = build_step(
        model,
        objective=lambda m, inp: m(inp).sum(),
        optimizer=optimizer,
        example_args=(x,),
        finalize=False,
    )
    assert not is_finalized(unfinalized)
    assert unfinalized.bindings.get("unfinalized") is True
    assert "finalized_tasks" not in unfinalized.bindings

    with pytest.raises(ValueError, match="must be finalized"):
        measure_computation(unfinalized)

    finalized = finalize_tasks(unfinalized, torch.device("cuda", 0))
    assert is_finalized(finalized)
    assert "unfinalized" not in finalized.bindings
    assert set(finalized.executables).issubset(finalized.bindings["finalized_tasks"])

    measurements = measure_computation(
        finalized, warmup_seconds=0.01, measure_seconds=0.01
    )
    assert measurements.tasks
