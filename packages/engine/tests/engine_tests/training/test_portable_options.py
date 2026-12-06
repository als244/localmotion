"""Portable phase records preserve the existing engine's option meanings."""

from localmotion.artifacts._values import encoded
from localmotion.parallelism import Parallelism
from localmotion.planning.memory_search import SearchOptions
from localmotion.task.measurement_options import MeasurementOptions
from localmotion_client.preparation import (
    MeasurementConfig as PortableMeasurementOptions,
)
from localmotion_client.preparation import PlanningOptions
from localmotion_client.protocol.codec import encode
from localmotion_client.protocol.requests import OperationRequest, RequestIdentity


def test_portable_measurement_defaults_decode_to_exact_existing_policy():
    portable = PortableMeasurementOptions()
    assert MeasurementOptions.from_dict(portable.to_dict()) == MeasurementOptions()
    changed = PortableMeasurementOptions(
        minimum_samples=5, maximum_samples=10, measurement_seconds=0.5
    )
    assert MeasurementOptions.from_dict(changed.to_dict()).measurement_seconds == 0.5


def test_planning_records_carry_existing_search_serialization():
    original = SearchOptions()
    portable = PlanningOptions(
        microbatch_counts=[1, 2], search=original.to_dict(), workers=2
    )
    restored = SearchOptions.from_dict(portable.to_dict()["search"], "search")
    assert restored.to_dict() == original.to_dict()
    parallelism = Parallelism.dp(ranks_per_replica=2, min_shard_bytes=0)
    assert Parallelism.from_dict(parallelism.to_dict()) == parallelism


def test_wire_metadata_uses_engine_artifact_canonical_json_convention():
    request = OperationRequest(
        RequestIdentity("request", "run", 1, "writer", 1, "server"), "optim_step"
    )
    assert encode(request) == encoded(
        {"version": 1, "kind": "compute.request", "value": request.to_dict()}
    )
