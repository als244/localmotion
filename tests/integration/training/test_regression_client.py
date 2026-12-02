"""Global regression inputs and portable DP setup for the numerical service oracle."""

import numpy as np
import pytest

from localmotion.parallelism import Parallelism
from localmotion.training.components import load_registry
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from workload_tests.service.helpers._regression_batches import (
    SyntheticBatches,
    regression_request,
)


def test_global_inputs_are_repeatable_distinct_and_mean_normalized():
    source = SyntheticBatches(ranks=2)
    batch = source[0]
    assert len(batch) == 16
    assert not np.array_equal(batch[0].inputs["value"], batch[8].inputs["value"])
    assert not np.array_equal(batch[0].inputs["value"], source[1][0].inputs["value"])
    for first, restored in zip(batch, SyntheticBatches(ranks=2)[0], strict=True):
        np.testing.assert_array_equal(first.inputs["value"], restored.inputs["value"])
        np.testing.assert_array_equal(
            first.loss_inputs["targets"], restored.loss_inputs["targets"]
        )
    assert sum(row.loss_inputs["weights"] * 8 for row in batch) == 1
    batch[0].inputs["value"].fill(99)
    assert not np.array_equal(batch[0].inputs["value"], source[0][0].inputs["value"])


@pytest.mark.parametrize("ranks", [1, 2])
def test_settings_use_generic_dp_and_cover_the_global_scheduled_cap(ranks):
    request = regression_request(ranks, pieces=1)
    (generic,) = request["build_candidates"].parallelism
    assert isinstance(generic, Parallelism)
    assert generic == Parallelism.dp(ranks_per_replica=ranks, inputs=generic.inputs)
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        **request,
    )
    layouts = prepare_layouts(setup)
    # Whole updates (the default) prepare step, plus forward for predictions.
    assert {key.operation for key in layouts.families} == {"step", "forward"}
    assert setup.context.parallelism == generic
    for rows in layouts.families.values():
        for row in rows:
            assert (
                sum(buffer.max_datums for buffer in row.candidate.schedule.buffers)
                == 8 * ranks
            )
