"""PresetDefaults records preserve requested choices before server resolution."""

from dataclasses import replace

import pytest

from localmotion_client.config.preparation import PresetDefaults
from localmotion_client.preparation import (
    BuildCandidates,
    BuildCase,
    BuildOptions,
    MeasurementConfig,
    PlanningOptions,
    Policy,
)
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.components import ComponentSource
from localmotion_client.protocol.preparation import ResolvedPreparation


def test_preparation_roundtrip_keeps_explicit_unchunked_choices_and_counts():
    value = PresetDefaults(
        build=BuildOptions(partition=Policy("external/checkpoint_blocks@1")),
        candidates=BuildCandidates(
            microbatch_sizes=[1, 2, 4],
            chunking=[None, Policy("external/chunks@1", {"size": 32})],
        ),
        planning=PlanningOptions(microbatch_counts=[1, 2, 4]),
        measurement=MeasurementConfig(),
        external_headroom_bytes=768 << 20,
    )
    restored = decode(encode(value))
    assert restored == value
    assert restored.candidates.chunking[0] is None
    assert restored.planning.microbatch_counts == (1, 2, 4)
    assert restored.external_headroom_bytes == 768 << 20


def test_fixed_unchunked_and_unspecified_options_remain_distinct():
    assert BuildOptions().to_dict() == {}
    assert BuildOptions(chunking=None).to_dict() == {"chunking": None}
    assert BuildOptions.from_dict({"chunking": None}) == BuildOptions(chunking=None)
    with pytest.raises(ValueError, match="both a fixed value"):
        PresetDefaults(
            build=BuildOptions(chunking=None),
            candidates=BuildCandidates(chunking=[None]),
        )


def test_complete_cases_express_coupled_choices_without_cross_expansion():
    value = PresetDefaults(
        candidates=BuildCandidates(
            cases=[
                BuildCase(1, BuildOptions(chunking=None)),
                BuildCase(
                    2, BuildOptions(chunking=Policy("external/chunks@1", {"size": 8}))
                ),
            ]
        )
    )
    assert decode(encode(value)) == value
    assert len(value.candidates.cases) == 2


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BuildCandidates(microbatch_sizes=[]),
        lambda: BuildCandidates(microbatch_sizes=[1, 1]),
        lambda: BuildCandidates(chunking=[None, None]),
        lambda: BuildCandidates(cases=[BuildCase(1)], microbatch_sizes=[1]),
        lambda: BuildOptions(chunking=lambda: None),
        lambda: BuildOptions.from_dict({"misspelled": None}),
        lambda: PlanningOptions(microbatch_counts=[True]),
        lambda: PlanningOptions(microbatch_counts=[0]),
        lambda: PlanningOptions(recompute_fractions=[1.1]),
        lambda: PlanningOptions(recompute_fractions=[True]),
        lambda: PlanningOptions(recompute_fractions=["1/0"]),
        lambda: PlanningOptions(tail_save_counts=[-1]),
        lambda: MeasurementConfig(minimum_samples=4, maximum_samples=3),
        lambda: MeasurementConfig(measurement_seconds=float("nan")),
        lambda: PresetDefaults(external_headroom_bytes=-1),
        lambda: PresetDefaults(external_headroom_bytes=True),
        lambda: PresetDefaults(external_headroom_bytes=0.5),
        lambda: PresetDefaults(
            build=BuildOptions(chunking=None),
            candidates=BuildCandidates(
                cases=[BuildCase(1, BuildOptions(chunking=None))]
            ),
        ),
    ],
)
def test_invalid_or_conflicting_choices_fail_before_any_preparation(factory):
    with pytest.raises((ValueError, TypeError)):
        factory()


def test_resolved_preparation_is_portable_immutable_and_complete():
    value = ResolvedPreparation(
        "external/preset@1",
        ComponentSource("external", "1", "a" * 64),
        [
            BuildCase(
                2,
                BuildOptions(
                    partition=Policy("external/whole@1"),
                    chunking=None,
                    graph_pair_policy=None,
                ),
            )
        ],
        MeasurementConfig(),
        PlanningOptions(
            microbatch_counts=[1, 2],
            search={"engine_record": "opaque to SDK"},
            workers=0,
        ),
        {"cases.0.microbatch_size": "explicit"},
    )
    assert decode(encode(value)) == value
    with pytest.raises(TypeError):
        value.origins["cases.0.microbatch_size"] = "preset"
    for change in (
        {"cases": [BuildCase(2)]},
        {"cases": [*value.cases, *value.cases]},
        {"origins": {"setting": "guessed"}},
        {"planning": PlanningOptions(microbatch_counts=[1], search={})},
        {"external_headroom_bytes": -1},
        {"external_headroom_bytes": True},
    ):
        with pytest.raises(ValueError):
            replace(value, **change)


def test_omitted_workers_is_distinct_from_explicit_all_cpus():
    assert PlanningOptions().workers is None
    assert PlanningOptions(workers=0).workers == 0
    assert PresetDefaults().external_headroom_bytes is None
    assert PresetDefaults(external_headroom_bytes=0).external_headroom_bytes == 0


def test_planning_axes_and_named_sparse_cases_roundtrip():
    from localmotion_client import Memory, PlanCandidates, PlanCase, TransferRates

    small, large = Memory(12, 32), Memory(24, 32)
    pcie = TransferRates("pcie", fetch_gib_per_second=20)
    axes = PlanCandidates(
        memory=[small, large],
        communication=[pcie],
        optimizer_ordering=["tail", "stage_interleaved"],
        data_orderings=[(1, 4), (4, 1)],
        recompute_fractions=[0, 1],
    )
    assert len(axes.expand()) == 8
    assert {case.communication for case in axes.expand()} == {None, pcie}
    assert PlanCandidates.from_dict(axes.to_dict()) == axes
    sparse = PlanCandidates(
        cases=[
            PlanCase("observed", memory=small),
            PlanCase(
                "alternate", memory=large, communication=pcie, optimizer_ordering="tail"
            ),
        ]
    )
    assert [case.base_name for case in sparse.expand()] == ["observed", "alternate"]
    assert PlanCandidates().expand()[0].optimizer_ordering is None
    assert [case.optimizer_ordering for case in sparse.expand()] == [None, "tail"]
    assert PlanCandidates.from_dict(sparse.to_dict()) == sparse
    with pytest.raises(ValueError):
        PlanCandidates(cases=sparse.cases, memory=[small])
    with pytest.raises(ValueError):
        PlanCandidates(
            cases=[PlanCase("repeat", memory=small), PlanCase("repeat", memory=large)]
        )
    with pytest.raises(ValueError):
        PlanCandidates(
            communication=[pcie, TransferRates("pcie", fetch_gib_per_second=24)]
        )


def test_overlap_rates_roundtrip_without_changing_existing_settings():
    from localmotion_client import OverlapRates, PlanCandidates, PlanCase, TransferRates
    from localmotion_client.config import PlanningOptions

    assert "overlap" not in TransferRates("simple", fetch_gib_per_second=4).to_dict()
    assert "communication" not in PlanningOptions().to_dict()
    scenario = TransferRates(
        "fabric",
        overlap=OverlapRates(
            scope="inter_node",
            group_size=4,
            compute=0.97,
            collective_during_compute=0.94,
        ),
    )
    for obj in (
        PlanCandidates(cases=[PlanCase(communication=scenario)]),
        PlanningOptions(communication=scenario),
    ):
        assert type(obj).from_dict(obj.to_dict()) == obj
    for rule in (
        dict(),
        dict(fetch=0),
        dict(fetch=1.01),
        dict(compute=float("nan")),
        dict(compute=True),
        dict(scope="gpu", evict=0.1),
        dict(group_size=1, compute=0.1),
        dict(min_bytes=4, max_bytes=3, evict=0.2),
    ):
        with pytest.raises(ValueError):
            OverlapRates(**rule)
    with pytest.raises(ValueError, match="mode"):
        TransferRates("test", mode="guess", overlap=scenario.overlap)
