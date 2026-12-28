"""Logical text capacity, physical rank views and independent ownership groups."""

import numpy as np
import pytest

from localmotion.training.components import load_registry
from localmotion.training.preparation.capture.rank_reuse import _capture_keys
from localmotion.training.preparation.capture.representative import (
    representative_inputs,
)
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Optimizer,
)
from localmotion_client.parallelism import (
    Parallelism,
    context_parallel,
    data_parallel,
    expert_parallel,
)


def _prepare(family, base, size, tokens=32, *, preset="tiny"):
    return resolve_training(
        load_registry(["localmotion-workloads"]),
        model=Model(family, config={"preset": preset}),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 64,
                "max_sequence_length": 32,
                "max_sequences": 8,
            },
            typical={"sequence_length": 11},
        ),
        operations={"step": ["metrics"], "forward": ["metrics", "logprobs"]},
        memory=Memory(4, 1),
        build_candidates=BuildCandidates(
            parallelism=[context_parallel(base, size=size)], microbatch_sizes=[tokens]
        ),
    )


@pytest.mark.parametrize(
    ("family", "preset"),
    [
        ("llama3", "8b"),
        ("qwen3", "8b"),
        ("olmoe", "7b-a1b"),
        ("qwen3moe", "30b-a3b"),
        ("qwen35", "9b"),
        ("qwen35moe", "35b-a3b"),
        ("qwen35moe", "397b-a17b"),
        ("qwen35moe", "2.4t-a95b"),
        ("qwen4moe", "35b-a3b"),
        ("inkling2_mini", "published"),
        ("glm53", "published"),
        ("glm53_flash", "published"),
    ],
)
def test_published_head_counts_accept_eight_way_context(family, preset):
    setup = _prepare(family, data_parallel(8), 8, preset=preset)
    assert setup.context.parallelism.inputs.partitions.groups == (tuple(range(8)),)
    # All eight ranks can share each operation's capture, while the three
    # requested operation/output combinations remain distinct.
    inventory = capture_inventory(prepare_layouts(setup))
    captures = {}
    for t in inventory.templates.values():
        with representative_inputs(
            t.binding.inputs, t.representative, max_bytes=1 << 20
        ) as sample:
            _, key = _capture_keys(t, sample)
        assert key is not None
        captures.setdefault(key, set()).add(t.binding.logical_rank)
    assert len(captures) == 3
    assert all(ranks == set(range(8)) for ranks in captures.values())


def test_context_partitions_compose_with_storage_and_expert_groups():
    for base in (
        data_parallel(8, ranks_per_replica=4),
        expert_parallel(
            8, experts=["blocks.*.moe.experts.*"], ranks_per_expert_group=8
        ),
    ):
        assert "context_parallel" not in base.inputs.to_dict()
        assert context_parallel(base, size=1) is base
        actual = context_parallel(base, size=2)
        assert actual.world_size == 8
        assert actual.inputs.partitions.groups == ((0, 1), (2, 3), (4, 5), (6, 7))
        assert actual.inputs.loss == "partitioned"
        assert actual.inputs.partition_count == 4
        assert actual.parameter_storage == base.parameter_storage
        assert actual.default_parameter_storage == base.default_parameter_storage
        assert actual.parameter_placements == base.parameter_placements
        for name in base.groups:
            assert actual.group(name) == base.group(name)
        assert Parallelism.from_dict(actual.to_dict()) == actual


@pytest.mark.parametrize(
    "family", ["llama3", "qwen4moe", "inkling2_mini", "glm53", "glm53_flash"]
)
def test_logical_documents_cross_a_shard_without_resetting_or_supervising_padding(
    family,
):
    setup = _prepare(family, data_parallel(4), 2)
    placement = setup.context.parallelism.inputs
    assert placement.outputs["logprobs"].mode == "concat"
    assert all(f.mode == "slice" and f.axis == 0 for f in placement.fields)
    assert (
        resolve_training(load_registry(["localmotion-workloads"]), setup.config).config
        == setup.config
    )
    inventory = capture_inventory(prepare_layouts(setup))
    seen = set()
    for template in inventory.templates.values():
        binding = template.binding.inputs
        rank = binding.layout.logical_rank
        seen.add(rank)
        assert binding.layout.buffer.fields[("inputs", "tokens")] == (32,)
        assert "context" in template.model_build.resources
        with representative_inputs(
            binding, template.representative, max_bytes=1 << 20
        ) as sample:
            for path in binding.layout.buffer.fields:
                assert sample.fields[path].shape == (1, 16)
            boundaries = sample.fields[("inputs", "context_boundaries")]
            np.testing.assert_array_equal(boundaries, (np.arange(3) - rank % 2) * 16)
            lengths = sample.fields[("inputs", "sequence_lengths")]
            assert lengths[:3].tolist() == [11, 11, 10]
            assert lengths[3:].sum() == 0
            if ("loss_inputs", "loss_mask") in sample.fields:
                mask = sample.fields[("loss_inputs", "loss_mask")]
                assert mask.sum() == (16 if rank % 2 == 0 else 6)
    assert seen == set(range(4))


@pytest.mark.parametrize("size", [0, 3, 8, True])
def test_invalid_group_width_rejected(size):
    with pytest.raises(ValueError, match="positive divisor"):
        context_parallel(data_parallel(8, ranks_per_replica=4), size=size)


def test_no_fallback_for_unsupported_shapes():
    with pytest.raises(ValueError, match="whole query heads"):
        _prepare("llama3", data_parallel(8), 8)
    with pytest.raises(ValueError, match="divide evenly"):
        capture_inventory(prepare_layouts(_prepare("llama3", data_parallel(2), 2, 31)))
    with pytest.raises(ValueError, match="unmodified"):
        context_parallel(data_parallel(2, fields=[("inputs", "tokens")]), size=2)


def test_capture_sharing_keeps_rank_specific_inputs(monkeypatch):
    from dataclasses import replace

    setup = _prepare("qwen4moe", data_parallel(2), 2)
    inventory = capture_inventory(prepare_layouts(setup))
    keys = {}
    for template in inventory.templates.values():
        binding = template.binding
        with representative_inputs(
            binding.inputs, template.representative, max_bytes=1 << 20
        ) as sample:
            exact, shareable = _capture_keys(template, sample)
            assert shareable is not None
            keys[binding.contract.key, binding.logical_rank] = exact, shareable
            build = replace(template.model_build, rank_independent_capture=False)
            assert (
                _capture_keys(replace(template, model_build=build), sample)[1] is None
            )

            contract = binding.contract
            objective = contract.objective
            component = replace(objective.component, rank_independent_capture=False)
            with monkeypatch.context() as patch:
                patch.setattr(
                    binding,
                    "contract",
                    replace(
                        contract, objective=replace(objective, component=component)
                    ),
                )
                assert _capture_keys(template, sample)[1] is None

    for op in {op for op, _ in keys}:
        left, right = keys[op, 0], keys[op, 1]
        assert left[0] != right[0]
        assert left[1] == right[1]
    assert len({key[1] for key in keys.values()}) == 3


@pytest.mark.cuda
def test_cp_reuse_matches_independent_build(tmp_path, monkeypatch):
    import torch

    from localmotion.training.preparation.capture import build
    from localmotion.training.preparation.capture.rank_reuse import RankCaptures

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    registry = load_registry(["localmotion-workloads"])
    inventory = capture_inventory(
        prepare_layouts(_prepare("llama3", data_parallel(2), 2))
    )
    a, b = sorted(
        (t for t in inventory.templates.values() if t.kind == "step"),
        key=lambda t: t.binding.logical_rank,
    )
    monkeypatch.setenv("LOCALMOTION_BUILD_CACHE_DIR", str(tmp_path / "cache"))
    reuse = RankCaptures(tmp_path)

    def capture(template, peers):
        return build.build_template(
            registry,
            inventory,
            template.id,
            target="cuda:0",
            rank_map={0: 0, 1: 1},
            finalize=False,
            rank_captures=peers,
        )

    first = capture(a, reuse)
    first.save(tmp_path / f"{a.id}.lm")
    reference = capture(b, None)
    # Neither an independent capture nor a warm per-rank hit is allowed here.
    monkeypatch.setattr(build, "load_cached_template_program", lambda *a, **kw: None)

    def unexpected(*args, **kwargs):
        pytest.fail("a second equivalent context rank repeated graph capture")

    monkeypatch.setattr(build, "build_operation", unexpected)
    shared = capture(b, reuse)
    assert first.bindings["task_inputs"] != shared.bindings["task_inputs"]
    assert shared.to_dict() == reference.to_dict()
    assert shared.executables == reference.executables


def test_composed_teacher_targets_and_evaluation_on_packed_context_shards():
    objective = Objective.sum(
        {
            "hard": Objective("cross_entropy"),
            "teacher": Objective("kl_distill", config={"top_k": 3}),
        }
    )
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=Model("qwen3", config={"preset": "tiny"}),
        objective=objective,
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 64,
                "max_sequence_length": 32,
                "max_sequences": 8,
            },
            typical={"sequence_length": 11},
        ),
        operations={
            "step": ["metrics"],
            "forward": ["sequence_nll", "accuracy", "logprobs"],
        },
        memory=Memory(4, 1),
        build_candidates=BuildCandidates(
            parallelism=[context_parallel(data_parallel(2), size=2)],
            microbatch_sizes=[32],
        ),
    )
    inventory = capture_inventory(prepare_layouts(setup))
    seen = set()
    for template in inventory.templates.values():
        binding = template.binding
        key = binding.contract.key.outputs
        seen.add((key, binding.logical_rank))
        with representative_inputs(
            binding.inputs, template.representative, max_bytes=1 << 20
        ) as sample:
            if key == "metrics":
                for name in ("target_ids", "target_probs"):
                    assert sample.fields["loss_inputs", name].shape == (1, 16, 3)
            if key == "sequence_nll":
                assert binding.outputs._rule("hard.sequence_nll").mode == "sum"
                offsets = sample.fields["loss_inputs", "datum_offsets"]
                np.testing.assert_array_equal(
                    offsets[:3], [0, 11, 16] if binding.logical_rank == 0 else [0, 0, 6]
                )
            else:
                assert ("loss_inputs", "datum_offsets") not in sample.fields
            if key == "logprobs":
                assert binding.outputs.worker_shape(
                    "hard.logprobs", 0, binding.logical_rank
                ) == (16,)
    assert len(seen) == 8
