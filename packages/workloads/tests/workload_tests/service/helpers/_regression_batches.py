"""Caller-owned deterministic global batches, with no framework imports."""

import numpy as np

from localmotion_client import Datum


class SyntheticBatches:
    def __init__(self, *, ranks, samples_per_rank=8, seed=711):
        self.ranks, self.samples_per_rank, self.seed = ranks, samples_per_rank, seed
        self.identity = {
            "generator": "numpy.PCG64.standard_normal.float32@1",
            "numpy": np.__version__,
            "ranks": ranks,
            "samples_per_rank": samples_per_rank,
            "seed": seed,
        }

    def __getitem__(self, index):
        if type(index) is not int or index < 0:
            raise IndexError("update index must be a nonnegative integer")
        batch = []
        for rank in range(self.ranks):
            generator = np.random.Generator(
                np.random.PCG64(self.seed + rank * 1_000_003 + index)
            )
            values = generator.standard_normal((self.samples_per_rank, 16), np.float32)
            targets = generator.standard_normal((self.samples_per_rank, 8), np.float32)
            batch.extend(
                Datum(
                    {"value": value},
                    {
                        "targets": target,
                        "weights": 1 / (self.ranks * self.samples_per_rank * 8),
                    },
                )
                for value, target in zip(values, targets, strict=True)
            )
        return batch


def regression_request(ranks, pieces):
    from localmotion_client import (
        BatchConfig,
        BuildCandidates,
        Memory,
        Model,
        Objective,
        Optimizer,
        Weights,
    )
    from localmotion_client.parallelism import data_parallel
    from localmotion_client.preparation import PlanningOptions

    layout = data_parallel(
        ranks,
        fields=(
            ("inputs", "value"),
            ("loss_inputs", "targets"),
            ("loss_inputs", "valid"),
            ("loss_inputs", "weights"),
        ),
        outputs={"prediction": {"mode": "leader", "axis": None}},
    )
    return dict(
        model=Model("regression", initialize=Weights.random(seed=0)),
        objective=Objective("weighted_squared_error"),
        optimizer=Optimizer(
            "adamw",
            defaults={"lr": 0.001},
            precision={"gradient_dtype": "float32", "opt_state_dtype": "float32"},
        ),
        global_batch=BatchConfig(limits={"max_examples": 8 * ranks}),
        memory=Memory(2 if ranks == 1 else 4, 0.125),
        operations={
            "step" if pieces == 1 else "forward_backward": ["metrics"],
            "forward": ["predictions"],
        },
        build_candidates=BuildCandidates(microbatch_sizes=[8], parallelism=[layout]),
        planning=PlanningOptions(microbatch_counts=[1]),
    )
