"""Default text shapes stay separate from logical capacity and execution policy."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from localmotion.errors import PlanInfeasibleError
from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.planning.validation import _orderings
from localmotion.training.preparation.setup import resolve_plan_setup, resolve_training
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Objective,
    Optimizer,
    TrainingSetup,
)
from localmotion_client.config.preparation import PresetDefaults
from localmotion_client.parallelism import data_parallel
from localmotion_client.text import text_build_candidates
from localmotion_workloads.inputs.text.preparation import defaults
from workload_tests.components.test_llama_component import settings


@pytest.mark.parametrize(
    "cap,length,partitions,sizes,counts",
    [
        (65536, 128, 1, (128, 4096, 16384), (1, 4, 16, 512)),
        (524288, 128, 8, (128, 4096, 16384), (1, 4, 16, 512)),
        (131072, 8192, 1, (8192, 16384, 32768), (1, 4, 8, 16)),
        (2097152, 4096, 8, (4096, 8192, 16384), (1, 16, 32, 64)),
        (12, 4, 1, (4, 8, 12), (1, 3)),
        (8, 16, 1, (8,), (1,)),
        (8, 4, 2, (4,), (1,)),
    ],
)
def test_default_shapes_follow_sequence_bound_and_logical_input_partitions(
    cap, length, partitions, sizes, counts
):
    context = SimpleNamespace(
        requested=PresetDefaults(),
        model=SimpleNamespace(config={"architecture": {"max_seq_len": length}}),
        batches=[
            BatchConfig(
                limits={
                    "token_capacity": cap,
                    "max_sequence_length": length,
                    "max_sequences": 1024,
                }
            )
        ],
        parallelism=SimpleNamespace(inputs=SimpleNamespace(partition_count=partitions)),
    )
    result = defaults(context, preset="fixture")
    assert result.candidates.microbatch_sizes == sizes
    assert result.planning.microbatch_counts == counts
    assert not result.build.values
    assert result.candidates.chunking is result.candidates.graph_pair_policies is None


def test_resolved_default_compares_full_steps_and_every_depth_breadth_ordering():
    registry = load_registry(["localmotion-workloads"])
    setup = resolve_training(
        registry,
        model=settings(capacity=8192),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 131072,
                "max_sequence_length": 8192,
                "max_sequences": 1024,
            }
        ),
        memory=Memory(24, 128),
    )
    cases = setup.config.preparation.cases
    assert [case.microbatch_size for case in cases] == [8192, 16384, 32768]
    assert all(case.build.values["chunking"] is None for case in cases)
    assert all(case.build.values["graph_pair_policy"] is None for case in cases)
    expanded = next(iter(setup.expansions.values()))
    assert {
        (cases[row.case].microbatch_size, row.count)
        for row in expanded.candidates
        if cases[row.case].microbatch_size * row.count == 131072
    } == {(8192, 16), (16384, 8), (32768, 4)}
    assert all(
        cases[row.case].microbatch_size * row.count <= 131072
        for row in expanded.candidates
    )
    inventory = capture_inventory(prepare_layouts(setup))
    # Counts and traversals reuse the three requested training captures.
    assert len(inventory.templates) == 3
    for family in inventory.families.values():
        for row in family:
            count = row.layout.candidate.count
            assert [(order.depth, order.breadth) for order in _orderings(row)] == [
                (depth, count // depth)
                for depth in range(1, count + 1)
                if count % depth == 0
            ]


@pytest.mark.parametrize("maximum,expected", [(None, 128), (16, 16), (256, 256)])
def test_sequence_capacity_is_per_microbatch_and_kernel_bound_is_per_sequence(
    maximum, expected
):
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=settings(capacity=131072),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 2097152,
                "max_sequence_length": 4096,
                "max_sequences": 8192,
            }
        ),
        memory=Memory(24, 128),
        build_candidates=text_build_candidates(
            microbatch_tokens=[65536],
            max_sequences_per_microbatch=maximum,
        ),
    )
    inventory = capture_inventory(prepare_layouts(setup))
    for template in inventory.templates.values():
        inputs = template.binding.inputs
        assert inputs.layout.buffer.max_datums == expected
        assert inputs.layout.limits["max_sequence_length"] == 4096
        assert template.model_build.config["sequence_length_bound"] == 4096
        assert template.model_build.config["architecture"]["max_seq_len"] == 131072
        assert inputs.shapes["inputs", "sequence_lengths"] == (expected + 16,)


def test_distinct_sequence_bounds_do_not_reuse_the_same_capture():
    batch = BatchConfig(
        limits={
            "token_capacity": 16,
            "max_sequence_length": 4,
            "max_sequences": 8,
        }
    )
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=settings(capacity=16),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        memory=Memory(1, 1),
        global_batch=[
            batch,
            replace(batch, limits={**batch.limits, "max_sequence_length": 8}),
        ],
        build_candidates=text_build_candidates(microbatch_tokens=[16]),
    )
    inventory = capture_inventory(prepare_layouts(setup))
    assert {
        t.model_build.config["sequence_length_bound"]
        for t in inventory.templates.values()
    } == {4, 8}


def test_packed_capture_limits_survive_update_sizing_and_artifact_roundtrip():
    registry = load_registry(["localmotion-workloads"])
    workload = TrainingSetup(
        model=settings(capacity=16),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
    )
    candidates = BuildCandidates(
        microbatch_sizes=[8, 16],
        parallelism=[data_parallel(2)],
        microbatch_limits={"max_sequence_length": 4, "max_sequences": 3},
        typical={"sequence_length": 2},
    )
    captured = resolve_training(registry, workload, build_candidates=candidates)
    assert captured.config.batches == ()
    assert captured.config.preparation.planning.microbatch_counts == (1,)
    original = capture_inventory(prepare_layouts(captured))
    for template in original.templates.values():
        inputs = template.binding.inputs
        assert inputs.layout.buffer.max_datums == 3
        assert inputs.layout.limits["max_sequence_length"] == 4
    for tokens, slots, counts in ((16, 6, (1,)), (64, 12, (1, 2, 4))):
        target = BatchConfig(limits={"token_capacity": tokens})
        config = captured.with_global_batch(target)
        assert config.batches[0].limits == {
            "token_capacity": tokens,
            "max_sequence_length": 4,
            "max_sequences": slots,
        }
        assert config.preparation.planning.microbatch_counts == counts
        assert config == type(config).from_dict(config.to_dict())
        resolved = resolve_plan_setup(registry, config)
        assert resolved.capture_setup.config == captured.config
        replay = capture_inventory(prepare_layouts(resolved))
        if tokens == 64:
            assert replay.templates.keys() == original.templates.keys()
        else:
            assert replay.templates.keys() < original.templates.keys()
        assert (
            resolve_training(
                registry, workload, build_candidates=candidates, global_batch=target
            ).config
            == config
        )
    short_sequences = BatchConfig(limits={"token_capacity": 64, "max_sequences": 24})
    assert (
        captured.with_global_batch(short_sequences).batches[0].limits["max_sequences"]
        == 24
    )
    for limits in (
        {"token_capacity": 4},
        {"token_capacity": 17},
        {"token_capacity": 32, "max_sequence_length": 5},
    ):
        with pytest.raises(PlanInfeasibleError, match="microbatch"):
            captured.with_global_batch(BatchConfig(limits=limits))
    with pytest.raises(ValueError, match="requires microbatch_limits"):
        resolve_training(
            registry, workload, build_candidates=BuildCandidates(microbatch_sizes=[8])
        )


@pytest.mark.parametrize(
    "override,global_limit,slots", [(None, 512, 32), (16, 512, 16), (None, 16, 16)]
)
def test_typical_length_increases_only_implicit_slots(override, global_limit, slots):
    registry = load_registry(["localmotion-workloads"])
    setup = resolve_training(
        registry,
        model=settings(capacity=4096),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        memory=Memory(24, 128),
        global_batch=BatchConfig(
            limits=dict(
                token_capacity=65536,
                max_sequence_length=4096,
                max_sequences=global_limit,
            ),
            typical={"sequence_length": 256},
        ),
        build_candidates=text_build_candidates(
            microbatch_tokens=[8192], max_sequences_per_microbatch=override
        ),
    )
    preview = setup.preview()
    assert preview == type(preview).from_dict(preview.to_dict())
    assert f"8,192 tokens, {slots} sequence slots" in preview.summary()
    assert ("50% fill" in preview.summary()) == (slots == 16)
    assert ("Check max_sequences" in preview.summary()) == (slots == 16)
    if slots == 32:
        # Unset slots in an older saved config must keep the measured geometry.
        prep = setup.config.preparation
        old = replace(
            prep,
            cases=[replace(prep.cases[0], max_datums=None)],
            origins={
                k: v for k, v in prep.origins.items() if not k.endswith(".max_datums")
            },
        )
        restored = resolve_plan_setup(registry, replace(setup.config, preparation=old))
        assert "16 sequence slots" in restored.preview().summary()
