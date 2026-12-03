"""Setup arguments stay portable and retain explicit versus omitted choices."""

from dataclasses import replace

import pytest

from client_tests.test_training_config import resolved
from localmotion_client import BuildCandidates, Operation, Parallelism, ServiceClient
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.setup import TrainingSetup


def setup(**options):
    config = resolved()
    return TrainingSetup(
        config.model, config.objective, config.batches, config.memory, **options
    )


def test_setup_owns_nested_choices_without_resolving_or_inventing_defaults():
    operations = {"forward": ["prediction", Operation("prediction", "training")]}
    value = setup(operations=operations)
    operations["forward"].clear()
    assert len(value.operations["forward"]) == 2
    assert value.execution is value.optimizer is None
    assert decode(encode(value)) == value
    assert TrainingSetup.from_dict(value.to_dict()) == value
    one = replace(value, global_batch=value.global_batch[0])
    assert one == value


@pytest.mark.parametrize(
    "changes",
    [
        {"global_batch": []},
        {"global_batch": "file.json"},
        {"model": None},
        {"operations": {"forward": "prediction"}},
        {"operations": {"forward": []}},
        {"parallelism": []},
        {"parallelism": {"groups": {"custom": [[0]]}}},
        {"optimizer": lambda: None},
    ],
)
def test_setup_rejects_incomplete_or_executable_protocol_values(changes):
    with pytest.raises((TypeError, ValueError)):
        replace(setup(), **changes)


def test_remote_setup_never_accepts_factory_or_filesystem_keywords():
    with pytest.raises(ValueError, match="unknown fields"):
        TrainingSetup.from_dict({**setup().to_dict(), "factory": "/client/model.py"})


def test_canonical_wire_preserves_operation_and_output_default_order():
    value = setup(
        operations={
            "step": ["metrics"],
            "forward_backward": ["metrics", "other"],
            "forward": ["prediction", Operation("metrics", "training")],
        }
    )
    restored = decode(encode(value))
    assert tuple(restored.operations) == tuple(value.operations)
    assert restored == value
    wire = value.to_dict()
    wire["operations"].append(wire["operations"][0])
    with pytest.raises(ValueError, match="duplicate operation"):
        TrainingSetup.from_dict(wire)


@pytest.mark.parametrize(
    "declaration",
    [
        Parallelism.dp(ranks_per_replica=2, num_replicas=2),
        data_parallel(4),
        data_parallel(4, ranks_per_replica=2),
        data_parallel(
            2, fields=[("inputs", "tokens")], outputs={"pred": {"mode": "leader"}}
        ),
        expert_parallel(4, experts=["layers.*.experts.*"]),
    ],
)
def test_build_candidates_roundtrip_parallelism_objects_and_reject_raw_dicts(
    declaration,
):
    assert isinstance(declaration, Parallelism)
    choices = BuildCandidates(parallelism=[declaration])
    assert choices.parallelism == (declaration,)
    value = ServiceClient._setup(setup(), {"build_candidates": choices})
    assert decode(encode(value)) == value
    assert TrainingSetup.from_dict(value.to_dict()) == value
    with pytest.raises(TypeError, match="Parallelism"):
        BuildCandidates(parallelism=[declaration.to_dict()])


def test_dp_replica_width_repeats_storage_with_independent_rank_inputs():
    flat = data_parallel(16)
    layout = data_parallel(16, ranks_per_replica=8)
    assert layout == Parallelism.dp(
        ranks_per_replica=8, num_replicas=2, inputs=flat.inputs
    )
    assert layout.group("all_ranks").groups == (tuple(range(8)), tuple(range(8, 16)))
    for invalid in (7, 17, 0, -1, True):
        with pytest.raises(ValueError, match="ranks_per_replica"):
            data_parallel(16, ranks_per_replica=invalid)


def test_phase_keywords_preserve_saved_requests_and_stay_outside_the_workload():
    from localmotion_client import BuildCandidates, ServiceClient

    workload = setup()
    choices = BuildCandidates(microbatch_sizes=[1, 2])
    request = ServiceClient._setup(workload, {"build_candidates": choices})
    assert request.phase_options.candidates == choices
    assert decode(encode(request)) == request
    legacy = {**workload.to_dict(), "prepare": {"candidates": choices.to_dict()}}
    legacy["batch"] = legacy.pop("global_batch")
    assert TrainingSetup.from_dict(legacy) == request
    assert TrainingSetup.from_dict(workload.to_dict()) == workload
    with pytest.raises(TypeError, match="prepare"):
        ServiceClient._setup(
            None,
            {
                **dict(
                    model=workload.model,
                    objective=workload.objective,
                    global_batch=workload.global_batch,
                ),
                "prepare": {"candidates": {}},
            },
        )
