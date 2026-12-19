"""Prove that only a terminal write to matching persistent shards skips publication."""

from dataclasses import replace

import pytest

from localmotion import (
    Measurements,
    Parallelism,
    Program,
    TaskMeasurement,
    apply_measurements,
)
from localmotion.artifacts.program import TaskDefinition
from localmotion.communication.overlap import OverlapRoute
from localmotion.communication.requests import CollectiveRequest
from localmotion.ir import (
    AliasGroupSpec,
    DeviceSpec,
    MemoryLocation,
    MutationSpec,
    ObjectRole,
    ObjectSpec,
    ResidencySpec,
    ResourceKind,
    ResourceSpec,
    TaskSpec,
)
from localmotion.measurement.overlap_selection import planned_routes
from localmotion.planning.training.publications import elide_weight_gathers
from localmotion.schema import TASK_FORM_KEY


def measured_update(
    groups, *, stored_groups=None, device_output=False, tied_reader=False
):
    compute = ResourceSpec("gpu", ResourceKind.COMPUTE)
    destination = "weight"
    source = "owned"
    publication = {
        "name": "weight",
        "source": source,
        "destination": destination,
        TASK_FORM_KEY: "gather",
    }
    shard = {
        "groups": groups,
        "shard_bytes": 8,
        "padded_bytes": 16,
        "logical_bytes": 16,
        "dtype": "torch.uint8",
    }
    program = Program(
        devices=(DeviceSpec("gpu"),),
        alias_groups=(AliasGroupSpec("weights", "gpu", 16),),
        objects=(
            ObjectSpec(destination, "weights", 0, 16),
            ObjectSpec(source, "weights", 0, 8),
            ObjectSpec("tied", "weights", 4, 8),
        ),
        tasks=(
            TaskSpec(
                "update",
                compute,
                "update",
                inputs=(source,),
                mutations=(MutationSpec(source),),
                phase="optimizer",
            ),
            TaskSpec(
                "publish",
                compute,
                "gather",
                dependencies=("update",),
                inputs=(source, destination),
                mutations=(MutationSpec(destination),),
                phase="weight_communication",
            ),
            TaskSpec(
                "finish",
                compute,
                "finish",
                dependencies=("publish",),
                inputs=("tied",) if tied_reader else (),
            ),
        ),
        task_definitions=tuple(
            TaskDefinition(k, k, 0) for k in ("update", "gather", "finish")
        ),
        initial_residency=(ResidencySpec("weights", MemoryLocation.SPILL),),
        final_residency=(
            ResidencySpec(
                "weights",
                MemoryLocation.DEVICE if device_output else MemoryLocation.SPILL,
            ),
        ),
        parallelism=Parallelism.dp(ranks_per_replica=2, num_replicas=len(groups)),
        bindings={
            "optimizer_templates": [
                {"task_id": "opt", "mutations": [source], "publications": [publication]}
            ],
            "entrypoints": [
                {"task_id": name} for name in ("update", "publish", "finish")
            ],
            "task_names": {"publish": "opt.publish.weight"},
            "owned_parameter_views": {source: {"groups": groups}},
            "weight_shards": {"weights": {**shard, "groups": stored_groups or groups}},
            "collective_tasks": {
                "gather": {
                    "operation": "all_gather",
                    "groups": groups,
                    "tensor_bytes": 16,
                    "dtype": "torch.float32",
                    "inplace": True,
                }
            },
        },
    )
    return apply_measurements(
        program,
        Measurements(
            tasks={k: TaskMeasurement(1e-6) for k in ("update", "finish")},
            fixed_device_bytes=0,
            metadata={"memory_kind": "static"},
        ),
    )


def test_automatic_probes_keep_the_fetch_and_respect_later_readers():
    request = CollectiveRequest("all_gather", (1, 0), 16, "torch.float32", True)
    publish = OverlapRoute("publication", 8, 1e-6, (request,), standalone=True)
    fetch = OverlapRoute("fetch", 8, 1e-6, (replace(request, dtype="torch.uint8"),))
    routes = (publish, fetch)
    groups = (request.ranks,)
    assert planned_routes(measured_update(groups), routes) == (fetch,)
    for flags in ({"tied_reader": True}, {"device_output": True}):
        assert planned_routes(measured_update(groups, **flags), routes) == routes


@pytest.mark.parametrize("groups", [((1, 0),), ((1, 0), (3, 2))])
def test_terminal_shard_store_removes_publication_and_preserves_its_dependencies(
    groups,
):
    original = measured_update(groups)
    result = elide_weight_gathers(original)
    assert [t.task_id for t in result.program.tasks] == ["update", "finish"]
    assert result.program.tasks[-1].dependencies == ("update",)
    assert result.program.tasks[0].mutations == (MutationSpec("owned"),)
    assert (
        result.program.bindings["weight_shards"]
        == original.program.bindings["weight_shards"]
    )
    assert not result.program.bindings["collective_tasks"]
    assert not result.program.bindings["optimizer_templates"][0]["publications"]
    assert "gather" not in result.task_measurements
    assert (
        original.program.tasks[1].task_id == "publish"
        and elide_weight_gathers(result) is result
    )


def test_different_group_members_that_store_the_owned_range_need_no_publication():
    measured = measured_update(((0, 1), (2, 3)), stored_groups=((0, 3), (2, 1)))
    assert [t.task_id for t in elide_weight_gathers(measured).program.tasks] == [
        "update",
        "finish",
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"tied_reader": True},
        {"device_output": True},
        {"stored_groups": ((0, 1),)},
    ],
)
def test_full_consumers_and_different_owners_keep_publication(options):
    original = measured_update(((1, 0),), **options)
    assert elide_weight_gathers(original) is original


def test_replicated_weights_still_receive_other_ranks_updates():
    original = measured_update(((1, 0),))
    eager = replace(
        original,
        program=replace(
            original.program,
            bindings={**original.program.bindings, "weight_shards": {}},
        ),
    )
    assert elide_weight_gathers(eager) is eager


def test_full_weight_exposed_to_the_caller_keeps_publication():
    original = measured_update(((0, 1),))
    program = original.program
    result_view = replace(
        program.objects[0], object_id="result", role=ObjectRole.OUTPUT
    )
    public = replace(
        original, program=replace(program, objects=(*program.objects, result_view))
    )
    assert elide_weight_gathers(public) is public


def delayed_update(*, order="stage_delayed", edge=True, late=False, groups=((1, 0),)):
    original = elide_weight_gathers(measured_update(((1, 0),)))
    program = original.program
    update, end = program.tasks
    read = replace(
        end, task_id="read", dependencies=(), phase="backward", inputs=("tied",)
    )
    update = replace(update, dependencies=("read",) if edge else ())
    if late:
        end = replace(end, inputs=("weight",))
    return replace(
        original,
        program=replace(
            program,
            alias_groups=(replace(program.alias_groups[0], retain_spill_copy=True),),
            tasks=(read, update, end),
            objects=tuple(
                replace(o, role=ObjectRole.PARAMETER) for o in program.objects
            ),
            bindings={
                **program.bindings,
                "kind": "step",
                "optimizer_ordering": order,
                "owned_parameter_views": {
                    "owned": {
                        "groups": groups,
                        "elements": 4,
                        "dtype": "torch.bfloat16",
                    }
                },
            },
        ),
    )


def test_local_update_keeps_old_weight_edges_and_drops_rank_offset():
    from localmotion.parallelism.views import owned_view_offsets
    from localmotion.planning.training.optimizer_shards import local_optimizer_shards

    original = delayed_update()
    updated = local_optimizer_shards(original)
    plan = updated.program
    assert plan.tasks == original.program.tasks
    assert owned_view_offsets(original.program, 0, in_bytes=True) == {"owned": 8}
    assert owned_view_offsets(original.program, 1, in_bytes=True) == {"owned": 0}
    assert all(not owned_view_offsets(plan, rank) for rank in (0, 1))
    objects = {o.object_id: o.alias_group_id for o in plan.objects}
    assert objects["weight"] == objects["tied"] == "weights"
    local = objects["owned"]
    assert local != "weights"
    assert plan.bindings["optimizer_spill_sources"] == {local: "weights"}
    assert plan.alias_groups[-1].size_bytes == 8
    assert (
        plan.initial_residency[-1]
        == plan.final_residency[-1]
        == ResidencySpec(local, MemoryLocation.SPILL)
    )
    assert local_optimizer_shards(updated) is updated


@pytest.mark.parametrize(
    "options",
    [{"order": "tail"}, {"edge": False}, {"late": True}, {"groups": ((0, 1),)}],
)
def test_local_update_requires_terminal_ordered_write_to_matching_shard(options):
    from localmotion.planning.training.optimizer_shards import local_optimizer_shards

    measured = delayed_update(**options)
    assert local_optimizer_shards(measured) is measured
