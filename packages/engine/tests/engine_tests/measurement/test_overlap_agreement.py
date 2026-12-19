"""Paired probes agree on ordering without conflating rank-local kernel choices."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from localmotion.artifacts import TaskDefinition
from localmotion.communication.overlap import OverlapRoute
from localmotion.communication.requests import CollectiveRequest
from localmotion.measurement.cache_identity import task_identities
from localmotion.measurement.overlap import _probe_identity
from localmotion.schema import TASK_FORM_KEY


def program(binary):
    component = {TASK_FORM_KEY: "form", "inputs": [], "outputs": []}
    return SimpleNamespace(
        task_definitions=(TaskDefinition("form", binary),),
        bindings={
            "training_templates": [[]],
            "optimizer_templates": [component],
            "task_inputs": {"form": {"count": 0}},
            "manifests": {"form": {}},
        },
        setup={"gpu": "fixture"},
        resources={},
    )


def test_finalized_binary_changes_do_not_change_probe_order_but_invalidate_cache():
    left, right = program("rank-0-kernel"), program("rank-1-kernel")
    jobs = [{"optimizer": left.bindings["optimizer_templates"][0]}]
    arguments = dict(stages=None, trials=1)
    assert _probe_identity(left, (), jobs, **arguments) == _probe_identity(
        right, (), jobs, **arguments
    )
    a = task_identities(left, jobs, options=None, environment={})
    b = task_identities(right, jobs, options=None, environment={})
    assert a["form"]["implementation"] == "rank-0-kernel"
    assert b["form"]["implementation"] == "rank-1-kernel"
    assert a != b


def test_probe_forms_order_collective_geometry_and_sampling_must_still_agree():
    value = program("binary")
    jobs = [{"optimizer": value.bindings["optimizer_templates"][0]}]
    jobs += [{"gradient": {TASK_FORM_KEY: "reduction", "inputs": [], "outputs": []}}]
    route = OverlapRoute(
        "collective",
        16,
        1e-6,
        (CollectiveRequest("all_reduce", (0, 1), 16, "torch.float32"),),
    )
    arguments = dict(stages=None, trials=1)
    baseline = _probe_identity(value, (route,), jobs, **arguments)
    assert baseline != _probe_identity(value, (route,), jobs[::-1], **arguments)
    assert baseline != _probe_identity(value, (route,), jobs, stages=None, trials=2)
    assert baseline != _probe_identity(value, (route,), jobs, stages=[0], trials=1)
    other_route = replace(route, requests=(replace(route.requests[0], ranks=(1, 0)),))
    assert baseline != _probe_identity(value, (other_route,), jobs, **arguments)
    value.task_definitions = (TaskDefinition("different-form", "binary"),)
    assert baseline != _probe_identity(value, (route,), jobs, **arguments)


@pytest.mark.parametrize("invalid_local_target", [False, True])
@pytest.mark.parametrize("options", [{}, {"stages": [0]}, {"trials": 1}])
def test_different_worker_tasks_keep_missing_overlap_without_probing(
    monkeypatch, invalid_local_target, options
):
    from localmotion.measurement import overlap

    value = program("binary")
    value.bindings.pop("training_templates")
    value.bindings["kind"] = "optim_step"
    value.parallelism = SimpleNamespace(world_size=2)
    request = CollectiveRequest("all_reduce", (0, 1), 16, "torch.float32")
    route = OverlapRoute("collective", 16, 1e-6, (request,))
    closed = []

    class Groups:
        def __init__(self, **options):
            if options["startup_error"] is not None:
                raise ValueError(options["startup_error"])
            assert options["groups"] == [(0, 1)]

        def gather(self, identity):
            return [identity, "different-local-tasks"]

        def close(self):
            closed.append(True)

    def forbidden(*args, **kwargs):
        raise AssertionError("different worker tasks entered paired GPU measurement")

    monkeypatch.setattr(overlap, "GroupBindings", Groups)
    monkeypatch.setattr(overlap, "overlap_routes", lambda *args: (route,))
    monkeypatch.setattr(overlap, "collective_requests", lambda *args: (request,))
    monkeypatch.setattr(
        overlap, "resolve_device", lambda *args: SimpleNamespace(index=0)
    )
    monkeypatch.setattr(overlap, "require_compiled_device", lambda *args: None)
    monkeypatch.setattr(
        overlap,
        "build_setup",
        lambda *args: {} if invalid_local_target else value.setup,
    )
    monkeypatch.setattr(
        overlap.torch.cuda.memory, "get_allocator_backend", lambda: "native"
    )
    monkeypatch.setattr(overlap.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(overlap.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(overlap, "shared_backend_setup", forbidden)
    monkeypatch.setattr(overlap, "LoadedPreparations", forbidden)
    if options:
        # Explicit probes keep the full route inventory even when the planner
        # could elide a publication in its default traversal.
        monkeypatch.setattr(overlap, "planned_routes", forbidden)
    inputs = SimpleNamespace(program=value)
    communication = SimpleNamespace(topology={})
    if invalid_local_target:
        with pytest.raises(ValueError, match="device/toolchain differs"):
            overlap.measure_overlap(inputs, communication, **options)
        assert not closed
    else:
        result = overlap.measure_overlap(inputs, communication, **options)
        assert not result.tasks
        assert result.metadata["overlap_calibration"]["status"] == (
            "different_worker_tasks_not_probed"
        )
        assert closed == [True]
