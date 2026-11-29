"""Select assigned devices and bind prepared worker startup records."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

from localmotion.diagnostics.progress import phase
from localmotion.orchestration.launch.admission import (
    NodeAdmission,
)
from localmotion.orchestration.nodes.hardware import node_hardware
from localmotion.orchestration.nodes.selection import select_hardware
from localmotion.server.records.requests import RunIdentity
from localmotion.server.startup.memory import worker_device_request_bytes
from localmotion.server.startup.weights import ResolvedWeights
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.preparation.setup import ResolvedSetup
from localmotion.training.session.checkpoint import ResolvedCheckpoint
from localmotion.training.worker.checkpoint_records import RankRestore, RankWeights
from localmotion.training.worker.protocol import WorkerScope
from localmotion.training.worker.runtime import PreparedWorker
from localmotion_client import Resources
from localmotion_client.protocol.hardware import HardwareInventory
from localmotion_client.protocol.requests import ArtifactRef


def select_devices(
    node: NodeAdmission,
    setup: ResolvedSetup,
    *,
    wait: bool,
    resources: Resources | None = None,
    worker_resources: Sequence[Resources | None] = (),
    pool: str = "default",
) -> tuple[str, ...]:
    """Choose compatible assigned devices before acquiring any phase owner."""
    if setup.config.has_automatic_memory():
        # Describing the run sizes them, and the run records the sizes.
        raise ValueError(
            "a run is created from settings with sized memory budgets; describe "
            "settings with an automatic (zero) budget first"
        )
    ranks = setup.context.parallelism.world_size
    cooperating_groups = (
        None
        if setup.context.parallelism.inputs is None
        else setup.context.parallelism.inputs.partitions.groups
    )
    selection = select_hardware(
        HardwareInventory((node_hardware(node, pool=pool),)),
        ranks=ranks,
        device_bytes=worker_device_request_bytes(setup.config, ranks),
        resources=resources,
        worker_resources=worker_resources or None,
        cooperating_groups=cooperating_groups,
        wait=wait,
    )
    return tuple(worker.device.id for worker in selection.workers)


def resolve_workers(
    family: PreparedPlans,
    plans: ArtifactRef,
    identity: RunIdentity,
    server_incarnation: str,
    *,
    ranks: int,
    weights: list[ArtifactRef],
    checkpoint: ResolvedCheckpoint | None,
    weights_source: ResolvedWeights | None,
    initial_weights: ResolvedWeights | None,
) -> dict[int, PreparedWorker]:
    """Bind saved state and rank identities before claiming worker resources."""
    with phase("Resolve worker initialization and storage"):
        workers = {
            rank: PreparedWorker.resolve(
                family,
                WorkerScope(
                    identity.run_id,
                    server_incarnation,
                    "worker-" + uuid4().hex,
                    rank,
                ),
                bundle=plans,
                rank_map={worker: worker for worker in range(ranks)},
                weights=weights,
                restore=None
                if checkpoint is None
                else RankRestore(
                    checkpoint.reference,
                    checkpoint.manifest.info,
                    checkpoint.manifest.ranks[rank],
                ),
                initial_weights=None
                if initial_weights is None or weights_source is None
                else RankWeights(
                    weights_source.reference,
                    initial_weights.reference,
                    initial_weights.manifest.info,
                    initial_weights.manifest.ranks[rank],
                ),
            )
            for rank in sorted(family.plans)
        }
    return workers
