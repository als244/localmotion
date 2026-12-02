"""Shared text preparation accepts model and objective declarations from callers."""

import pytest

from localmotion.parallelism import Parallelism
from localmotion.training.components import load_registry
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
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.preparation import PlanningOptions
from localmotion_client.text import text_build_candidates


@pytest.mark.parametrize("family", ["llama3", "qwen3moe"])
def test_dp_fields_are_resolved_from_model_and_objective_before_build(family):
    setup = resolve_training(
        load_registry(["localmotion-workloads"]),
        model=Model(family, config={"preset": "tiny"}),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        global_batch=BatchConfig(
            limits={
                "token_capacity": 32,
                "max_sequence_length": 4,
                "max_sequences": 8,
            }
        ),
        memory=Memory(4, 1),
        build_candidates=BuildCandidates(parallelism=[data_parallel(8)]),
    )
    placement = setup.context.parallelism.inputs
    assert placement.partition_count == 8
    assert {field.path for field in placement.fields} == {
        tuple(field.path) for field in setup.context.schema.fields
    }
    assert all(field.mode == "replicate" for field in placement.fields)
    assert setup.config.to_dict()["parallelism"]["inputs"] == placement.to_dict()
    assert setup.config.origins["parallelism.inputs.fields"] == "engine_default"
    # Saved resolved settings have complete placement and survive re-resolution.
    assert (
        resolve_training(load_registry(["localmotion-workloads"]), setup.config).config
        == setup.config
    )


@pytest.mark.parametrize("family", ["llama3", "qwen3moe", "qwen35moe", "olmoe"])
def test_common_settings_prepare_multiple_models_with_the_same_scheduled_cap(family):
    model = Model(
        f"localmotion/{family}@1",
        config={"preset": "tiny", "architecture": {"max_seq_len": 4}},
    )
    tokens = Objective("localmotion/cross_entropy@1")
    objective = (
        tokens
        if family == "llama3"
        else Objective.sum(
            {"primary": tokens, "routing": Objective("localmotion/moe_balance@1")},
            weights={"routing": 0.25},
        )
    )
    registry = load_registry(["localmotion-workloads"])
    resolved = resolve_training(
        registry,
        model=model,
        objective=objective,
        optimizer=Optimizer("adamw"),
        memory=Memory(4, 1),
        global_batch=BatchConfig(
            limits={"token_capacity": 16, "max_sequence_length": 4, "max_sequences": 4}
        ),
        build_candidates=text_build_candidates(microbatch_tokens=[4, 8]),
        planning=PlanningOptions(
            microbatch_counts=[2, 4],
            recompute_fractions=["0", "1/2", "1"],
            tail_save_counts=[0, 2],
        ),
    )
    preview = resolved.preview()
    if family != "llama3":
        assert preview.config.objective.defaults["routing.weight"] == 0.25
        assert (
            preview.config.objective.config["terms"]["routing"]["config"][
                "include_padding"
            ]
            is False
        )
    search = preview.config.preparation.planning.to_dict()["search"]
    assert search["algorithm"]["options"]["resolution_options"] == ["0", "1/2", "1"]
    assert search["algorithm"]["options"]["tail_save_counts"] == [0, 2]
    layouts = prepare_layouts(resolve_training(registry, preview.config))
    for rows in layouts.families.values():
        for row in rows:
            assert (
                sum(
                    buffer.fields["inputs", "tokens"][0]
                    for buffer in row.candidate.schedule.buffers
                )
                <= 16
            )


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_parallelism_accepts_custom_fields_outputs_and_expert_parameter_names(ranks):
    fields = (("inputs", "features"), ("loss_inputs", "labels"))
    outputs = {"prediction": {"mode": "leader", "axis": None}}
    parsed = data_parallel(ranks, fields=fields, outputs=outputs)
    assert isinstance(parsed, Parallelism)
    assert parsed == Parallelism.dp(ranks_per_replica=ranks, inputs=parsed.inputs)
    experts = ("layers.*.bank", "layers.*.projection")
    parsed = expert_parallel(ranks, fields=fields, experts=experts, outputs=outputs)
    assert isinstance(parsed, Parallelism)
    assert set(parsed.parameter_placements) == set(experts)
    wire = parsed.to_dict()
    assert wire["inputs"]["outputs"] == outputs
    assert [entry["path"] for entry in wire["inputs"]["fields"]] == [
        list(path) for path in fields
    ]


@pytest.mark.parametrize("projection,experts", [(0, (0, 4)), (2, (0,)), (2, (0, 2, 4))])
def test_public_candidates_express_independent_projection_and_expert_chunks(
    projection, experts
):
    cases = text_build_candidates(
        microbatch_tokens=[8, 16], projection_chunks=[projection], moe_chunks=experts
    ).cases
    for capacity in (8, 16):
        chunks = [
            case.build.to_dict()["chunking"]
            for case in cases
            if case.microbatch_size == capacity
        ]
        assert len(chunks) == len(experts)
        for expert, chunk in zip(experts, chunks, strict=True):
            if expert == projection == 0:
                assert chunk is None
            else:
                assert chunk["config"]["chunk_size"] == (projection or capacity)
                assert chunk["config"]["expert_chunk_size"] == (expert or capacity)
