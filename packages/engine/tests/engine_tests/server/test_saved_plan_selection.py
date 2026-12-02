"""Apply real worker placement and host staging to a ranked plan collection."""

import hashlib
import zipfile

import pytest

from engine_tests.server.test_artifacts import store
from engine_tests.server.test_node_execution_interface import _make_factory
from localmotion.artifacts.collection import variant_collection, write_variants
from localmotion.orchestration.launch.admission import AssignedDevice
from localmotion.server.routes.artifacts import select_member
from localmotion.server.startup.creation import reserved_host_bytes
from localmotion.training.components import load_registry
from localmotion_client import Execution, Model, Weights
from localmotion_client.parallelism import data_parallel
from localmotion_client.protocol.creation import PlanSelection


def test_selection_picks_fastest_fitting_measured_winner_and_admits_named_plans(
    tmp_path,
):
    factory, admission, storage, _ = _make_factory(
        tmp_path,
        local_devices=(AssignedDevice("gpu-0", "0", 32 << 30, "GPU"),),
    )
    execution = Execution()
    host = admission.capacity.host_bytes - reserved_host_bytes(
        factory.limits, factory.base_host_bytes, execution.max_staging_bytes, 1
    )
    layout = data_parallel(1)
    registry = load_registry(factory.packages)
    model = registry.resolve_model(
        "localmotion/regression@1",
        settings=Model("localmotion/regression@1", initialize=Weights.random(seed=0)),
    ).settings
    rows = []
    members = tmp_path / "variants"
    members.mkdir()
    for name, device, host_bytes, scenario, alternative in (
        ("custom", 8, 0, "hypothetical", False),
        ("loser", 8, 0, "measured", True),
        ("too-large-gpu", 40, 0, "measured", False),
        ("too-large-host", 16, host - (64 << 10) + 1, "measured", False),
        ("fits", 16, host - (64 << 10), "measured", False),
        ("slow", 8, 0, "measured", False),
    ):
        index = len(rows)
        (members / f"{index}.lm").write_bytes(name.encode())
        rows.append(
            {
                "name": name,
                "scenario": scenario,
                "alternative": alternative,
                "estimated_step_seconds": float(index + 1),
                "settings": {"parallelism": layout.to_dict()},
                "worker_memory": [
                    {
                        "rank": 0,
                        "device_budget_bytes": device << 30,
                        "host_bytes": host_bytes,
                        "io_staging_bytes": 32 << 10,
                    }
                ],
                "execution": execution.to_dict(),
                "initialization": {"omits_frozen": False, "temporary": {"0": []}},
            }
        )
    group_path = tmp_path / "plans.lm"
    write_variants(group_path, "plans", tmp_path, rows)

    def check(row, request, artifacts, _model_from_bundle):
        factory.check_plan_placement(row, request, artifacts, lambda: model)

    try:
        with store(tmp_path) as artifacts, zipfile.ZipFile(group_path) as archive:
            group = variant_collection(archive, "plans")
            for name, expected in (
                (None, "fits"),
                ("custom", "custom"),
                ("loser", "loser"),
            ):
                reference = select_member(
                    artifacts, group, PlanSelection(name=name), check
                )
                assert reference.sha256 == hashlib.sha256(expected.encode()).hexdigest()
            with pytest.raises(ValueError, match="worker staging"):
                select_member(
                    artifacts, group, PlanSelection(name="too-large-host"), check
                )
            with pytest.raises(ValueError, match="unknown saved plan"):
                select_member(artifacts, group, PlanSelection(name="missing"), check)
    finally:
        storage.close()
        admission.close()
