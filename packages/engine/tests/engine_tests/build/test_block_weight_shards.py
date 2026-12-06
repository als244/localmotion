"""Compare a captured mixed-precision update and its physical publications."""

import pytest
import torch
from torch import nn

from engine_tests.checkpoint.test_weights import OwnedExecutor
from engine_tests.pytorch.representation_fixtures import BlockWeight
from localmotion import (
    Parallelism,
    ParameterStorage,
    build_step,
    load_checkpoint,
    save_checkpoint,
)
from localmotion.build.optimizer_parameters import _compute_shard
from localmotion.execution.tensors import tensor_entries
from localmotion.pytorch.executable import restore_executable
from localmotion.schema import TASK_FORM_KEY


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.packed = nn.Parameter(
            BlockWeight(
                torch.empty(32, dtype=torch.uint8, device="meta"),
                torch.empty(8, device="meta"),
            )
        )
        self.regular = nn.Parameter(
            torch.empty(64, dtype=torch.bfloat16, device="meta")
        )

    def forward(self, x):
        return x * self.packed + x * self.regular


def test_weight_shards_must_respect_encoding_boundaries():
    with pytest.raises(ValueError, match="encoding block"):
        _compute_shard(
            BlockWeight(torch.empty(24, dtype=torch.uint8), torch.empty(6)), 12, 4
        )


@pytest.mark.cuda
def test_mixed_packed_and_bf16_shards_match_the_full_update(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("compiled optimizer needs CUDA")
    model = Model()
    layout = Parallelism(
        ranks_per_replica=4,
        groups={"owners": ((0, 2, 1, 3),), "nodes": ((0, 1), (2, 3))},
        default_parameter_storage=ParameterStorage(
            group="owners",
            compute_weight_group="nodes",
            compute_weights="sharded",
            gradients="sharded",
            optimizer="sharded",
        ),
    )
    program = build_step(
        model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.125, foreach=False),
        master_dtype=torch.float32,
        grad_dtype=torch.float32,
        objective=lambda m, x: m(x).sum(),
        example_args=(torch.empty(64),),
        partition="whole",
        parallelism=layout,
    )
    physical = {
        row["object_id"]: row
        for row in program.bindings["optimizer_bindings"]
        if row["object_id"] is not None
    }
    form_keys = program.bindings["collective_tasks"]
    expected_sizes = {
        "compute.packed.payload": 16,
        "compute.packed.scale": 16,
        "compute.regular": 64,
    }
    functions = []
    for component in program.bindings["optimizer_templates"]:
        key = component[TASK_FORM_KEY]
        functions.append(
            (
                component,
                restore_executable(
                    program.executables[key],
                    dependencies=program.bindings.get("operator_dependencies", {}).get(
                        key, ()
                    ),
                ),
            )
        )
        for publication in component["publications"]:
            if publication.get("holder_exchange"):
                form = form_keys[publication[TASK_FORM_KEY]]
                assert form["tensor_bytes"] == expected_sizes.pop(publication["name"])
    assert not expected_sizes
    reference = {
        n: torch.linspace(-1, 1, 64, device="cuda") + i
        for i, n in enumerate(("regular", "packed"))
    }
    states = [{} for _ in range(4)]
    for i, state in enumerate(states):
        for binding in physical.values():
            name = binding["name"]
            if binding["role"] == "parameter":
                state[name] = reference[name][i * 16 : (i + 1) * 16].clone()
            else:
                state[name] = torch.zeros(
                    binding["shape"],
                    dtype=getattr(torch, binding["dtype"].split(".")[-1]),
                    device="cuda",
                )
    for step in range(3):
        grad = torch.arange(64, device="cuda") / 128 + step
        with torch.no_grad():
            for name in reference:
                reference[name].add_(grad, alpha=-0.125)
            for i, state in enumerate(states):
                for name in reference:
                    state["gradient." + name].copy_(grad[i * 16 : (i + 1) * 16])
                for comp, fn in functions:
                    assert not comp["host_inputs"]
                    fn(
                        *(
                            state[physical[slot["object_id"]]["name"]]
                            for slot in comp["inputs"]
                        )
                    )
            whole = BlockWeight(
                torch.empty(32, device="cuda", dtype=torch.uint8),
                torch.empty(8, device="cuda"),
            )
            whole.copy_(reference["packed"])
            for name, expected in (
                ("compute.regular", reference["regular"].bfloat16()),
                ("compute.packed.payload", whole.payload),
                ("compute.packed.scale", whole.scale),
            ):
                torch.testing.assert_close(
                    torch.cat([s[name] for s in states]), expected, rtol=0, atol=0
                )
            if step == 0:
                for rank in range(4):
                    owner = layout.group("owners").index(rank)
                    holder = layout.group("nodes").index(rank)
                    executor = OwnedExecutor(program, rank)
                    values = {
                        "master.packed": states[owner]["packed"],
                        "master.regular": states[owner]["regular"],
                        "packed.payload": whole.payload.chunk(2)[holder],
                        "packed.scale": whole.scale.chunk(2)[holder],
                        "regular": reference["regular"].bfloat16().chunk(2)[holder],
                    }
                    slots = {
                        name: executor.storage.aliases[obj]
                        for name, obj, _ in tensor_entries(executor.storage)
                        if name in values
                    }
                    assert slots.keys() == values.keys()
                    for name, alias in slots.items():
                        executor.values[alias].copy_(values[name])
                    path = tmp_path / f"rank-{rank}.lm"
                    save_checkpoint(executor, path)
                    restored = OwnedExecutor(program, rank)
                    load_checkpoint(restored, path)
                    for name, alias in slots.items():
                        torch.testing.assert_close(
                            restored.values[alias], values[name].cpu(), rtol=0, atol=0
                        )
                    for name in reference:
                        states[owner][name].copy_(
                            restored.values[slots[f"master.{name}"]]
                        )
