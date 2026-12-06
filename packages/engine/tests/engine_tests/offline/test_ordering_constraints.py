"""A forbidden traversal is a planning rejection, not a broken measurement run."""

from dataclasses import replace

import pytest

from engine_tests.offline._example import communication, measured
from localmotion import MemoryBudgets, plan_program
from localmotion.errors import PlanInfeasibleError
from localmotion.step import StepDataOrdering


@pytest.mark.parametrize(
    "reason",
    [
        "RNG effects require the original example order",
        "model mutations require the original example order",
    ],
)
def test_offline_planning_reports_the_saved_ordering_constraint(reason):
    source = measured()
    source = replace(
        source,
        program=replace(
            source.program,
            bindings={
                "training_templates": [[], []],
                "ordering_constraints": [reason],
            },
        ),
    )
    with pytest.raises(PlanInfeasibleError) as caught:
        plan_program(
            source,
            memory_budgets=MemoryBudgets(200, 64),
            communication_info=communication(),
            ordering=StepDataOrdering(1, 2),
        )
    assert caught.value.kind == "ordering_constraints"
    assert caught.value.diagnostics == (reason,)


def test_rng_ordering_uses_the_sdpa_dropout_probability():
    import torch

    from localmotion.build.lowering.training.program import _uses_rng

    graph = torch.fx.Graph()
    q = graph.placeholder("q")
    p = graph.placeholder("p")
    attention = torch.ops.aten.scaled_dot_product_attention.default
    assert not _uses_rng(graph.call_function(attention, (q, q, q)))
    assert not _uses_rng(graph.call_function(attention, (q, q, q, None, 0.0)))
    for dropout in (0.2, p):
        assert _uses_rng(
            graph.call_function(attention, (q, q, q), {"dropout_p": dropout})
        )
    assert _uses_rng(graph.call_function(torch.ops.aten.rand_like.default, (q,)))
