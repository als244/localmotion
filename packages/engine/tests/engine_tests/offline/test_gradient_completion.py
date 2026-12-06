"""Optimizer ordering, gradient ownership and cross-stream dependencies."""

from itertools import pairwise

import pytest

from localmotion.ir import MutationSpec, ResourceKind, ResourceSpec, TaskSpec
from localmotion.planning.training.communication import order_collectives
from localmotion.planning.training.optimizer import place_optimizer
from localmotion.planning.training.tasks import TrainingSequence
from localmotion.schema import TASK_FORM_KEY


@pytest.mark.parametrize("ordering", ["tail", "stage_interleaved"])
def test_reductions_stay_with_update_and_do_not_overlap_compute(ordering):
    compute = ResourceSpec("cuda_0", ResourceKind.COMPUTE)
    sequence = TrainingSequence(
        tasks=[
            TaskSpec(
                "invocation_start",
                ResourceSpec("cuda_0", ResourceKind.CONTROL),
                "start",
                requires_entrypoint=False,
            ),
            TaskSpec(
                "backward.0",
                compute,
                "backward",
                inputs=("weight",),
                outputs=("local",),
            ),
            TaskSpec(
                "backward.1",
                compute,
                "backward",
                inputs=("weight", "local"),
                mutations=(MutationSpec("local"),),
            ),
            TaskSpec("unrelated", compute, "backward", outputs=("other",)),
        ]
    )
    template = {
        "name": "weight",
        "source": "local",
        "stored": "reduced",
        "padding": None,
        "phases": [
            {TASK_FORM_KEY: "scatter", "operation": "reduce_scatter"},
            {TASK_FORM_KEY: "reduce", "operation": "all_reduce"},
        ],
    }
    component = {
        "task_id": "update",
        TASK_FORM_KEY: "adam",
        "inputs": [
            {"object_id": "weight", "leaf_index": 0},
            {"object_id": "reduced", "leaf_index": 1},
        ],
        "mutations": ["weight"],
        "reductions": [template],
        "publications": [
            {
                "name": "weight",
                TASK_FORM_KEY: "gather",
                "source": "owned",
                "destination": "weight",
            }
        ],
        "host_inputs": [],
        "replacements": [],
    }
    result = place_optimizer(
        sequence,
        [component],
        ordering=ordering,
        device_id="cuda_0",
        aliases={
            "weight": "w",
            "owned": "w",
            "local": "g",
            "reduced": "r",
            "other": "o",
        },
    )
    order_collectives(result)
    names = [task.task_id for task in result.tasks]
    begin = names.index("gradient.weight.0.reduce_scatter")
    block = result.tasks[begin : begin + 4]
    assert [task.phase for task in block] == [
        "gradient_communication",
        "gradient_communication",
        "optimizer",
        "weight_communication",
    ]
    assert all(task.resource == compute for task in block[:3])
    assert block[3].resource == ResourceSpec("cuda_0", ResourceKind.COMMUNICATION)
    assert {"backward.0", "backward.1"} <= set(block[0].dependencies)
    for before, after in pairwise(block):
        assert before.task_id in after.dependencies
    assert begin == (4 if ordering == "tail" else 3)
    assert block[0].outputs == (
        "reduced",
    )  # Do not modify spillable local contributions.
    assert {t.task_id for t in block} <= {e["task_id"] for e in result.entrypoints}


def test_delayed_update_overlaps_a_complete_backward_stage_with_replica_reductions():
    compute = ResourceSpec("cuda_0", ResourceKind.COMPUTE)
    communication = ResourceSpec("cuda_0", ResourceKind.COMMUNICATION)
    producer, second_write, next_a, next_b = (
        "example_0001.stage_0002.save.backward",
        "example_0000.stage_0002.save.backward",
        "example_0001.stage_0001.save.backward",
        "example_0000.stage_0001.save.backward",
    )
    sequence = TrainingSequence(
        tasks=[
            TaskSpec("invocation_start", compute, "control", requires_entrypoint=False),
            TaskSpec(
                producer, compute, "backward", outputs=("local",), phase="backward"
            ),
            TaskSpec(
                second_write,
                compute,
                "backward",
                inputs=("local",),
                mutations=(MutationSpec("local"),),
                phase="backward",
            ),
            TaskSpec(next_a, compute, "backward", phase="backward"),
            TaskSpec(next_b, compute, "backward", phase="backward"),
            TaskSpec(
                "example_0000.stage_0000.save.backward",
                compute,
                "backward",
                phase="backward",
            ),
        ]
    )
    component = {
        "task_id": "update",
        TASK_FORM_KEY: "adam",
        "inputs": [
            {"object_id": "weight", "leaf_index": 0},
            {"object_id": "reduced", "leaf_index": 1},
        ],
        "mutations": ["weight"],
        "host_inputs": [],
        "replacements": [],
        "reductions": [
            {
                "name": "weight",
                "source": "local",
                "stored": "reduced",
                "padding": None,
                "phases": [
                    {TASK_FORM_KEY: "scatter", "operation": "reduce_scatter"},
                    {TASK_FORM_KEY: "replica_sum", "operation": "all_reduce"},
                ],
            }
        ],
    }
    result = place_optimizer(
        sequence,
        [component],
        ordering="stage_delayed",
        aliases={k: k for k in ("local", "weight", "reduced")},
        device_id="cuda_0",
    )
    order_collectives(result)
    scatter, replica_sum, following_a, following_b, update, final = result.tasks[3:]
    assert (scatter.resource, replica_sum.resource) == (communication, communication)
    assert scatter.inputs == ("local",) and scatter.outputs == ("reduced",)
    assert {producer, second_write} <= set(scatter.dependencies)
    assert replica_sum.inputs == ("reduced",) and replica_sum.mutations == (
        MutationSpec("reduced"),
    )
    assert scatter.task_id in replica_sum.dependencies
    assert [following_a.task_id, following_b.task_id, update.task_id] == [
        next_a,
        next_b,
        "update",
    ]
    assert replica_sum.task_id in update.dependencies
    assert scatter.task_id not in following_a.dependencies
    assert following_b.resource == update.resource == final.resource == compute
