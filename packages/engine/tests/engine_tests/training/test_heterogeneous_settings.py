"""Phase 1 tests: per-worker settings, mixed GPUs, D4 copy rates, D9 outliers."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import pytest

from localmotion.artifacts.profiles import TaskProfile
from localmotion.communication.info import CommunicationInfo
from localmotion.orchestration.nodes.selection import (
    HardwareSelectionError,
    select_hardware,
)
from localmotion.parallelism import (
    GroupRef,
    InputFieldPlacement,
    InputPlacement,
    Parallelism,
)
from localmotion.server.startup.memory import (
    resolve_worker_memories,
    worker_device_request_bytes,
)
from localmotion.training.components import load_registry
from localmotion.training.components.preparation import scale_microbatch_sizes
from localmotion.training.preparation.planning.sharing import profile_outliers
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import (
    BatchConfig,
    Memory,
    Model,
    Objective,
    Optimizer,
    Preparation,
    Resources,
    Weights,
    WorkerSettings,
)
from localmotion_client.parallelism import data_parallel
from localmotion_client.preparation import BuildCandidates, PlanningOptions
from localmotion_client.protocol.hardware import (
    HardwareDevice,
    HardwareInventory,
    HardwareNode,
)


def test_scale_microbatch_sizes_exact_and_largest_remainder() -> None:
    assert scale_microbatch_sizes(2048, 2, (3.0, 1.0)) == (3072, 1024)
    assert scale_microbatch_sizes(8192, 2, (3.0, 1.0)) == (12288, 4096)
    assert scale_microbatch_sizes(10, 3, (1.0, 1.0, 1.0)) == (10, 10, 10)
    assert scale_microbatch_sizes(10, 3, None) == (10, 10, 10)
    # Largest-remainder rounding preserves total = 4 * 3 = 12
    assert scale_microbatch_sizes(4, 3, (1.0, 2.0, 2.0)) == (2, 5, 5)
    # Minimum 1 per partition preserved
    assert scale_microbatch_sizes(1, 2, (3.0, 1.0)) == (1, 1)


def test_resolve_training_with_unequal_input_shares_and_memory() -> None:
    registry = load_registry(("localmotion-workloads",))
    setup = resolve_training(
        registry,
        model=Model(
            "llama3", config={"preset": "tiny"}, initialize=Weights.random(seed=0)
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        parallelism=Parallelism.from_dict(data_parallel(2)),
        batch=BatchConfig(
            limits={
                "token_capacity": 4096,
                "max_sequence_length": 1024,
                "max_sequences": 16,
            }
        ),
        memory=Memory(24, 64),
        prepare=Preparation(
            candidates=BuildCandidates(microbatch_sizes=[2048]),
            planning=PlanningOptions(microbatch_counts=[1]),
        ),
        workers=[
            WorkerSettings(memory=Memory(24, 64), input_share=3),
            WorkerSettings(memory=Memory(16, 48), input_share=1),
        ],
    )
    assert len(setup.config.workers) == 2
    assert setup.config.worker_memory(0) == Memory(24, 64)
    assert setup.config.worker_memory(1) == Memory(16, 48)
    assert setup.config.worker_input_share(0) == 3.0
    assert setup.config.worker_input_share(1) == 1.0
    exp = next(iter(setup.expansions.values()))
    assert len(exp.candidates) == 1
    schedule = exp.candidates[0].schedule
    assert schedule.partitions[0][0].fields[("inputs", "tokens")] == (3072,)
    assert schedule.partitions[1][0].fields[("inputs", "tokens")] == (1024,)
    # Recheck round-trip from portable ResolvedTraining succeeds cleanly.
    rechecked = resolve_training(registry, config=setup.config)
    assert rechecked.config == setup.config


def test_resolve_training_rejects_unequal_shares_within_shared_partition() -> None:
    registry = load_registry(("localmotion-workloads",))
    # Two cooperating ranks sharing one input partition cannot have unequal input_share.
    parallelism = replace(
        Parallelism.from_dict(data_parallel(2)),
        inputs=InputPlacement(
            partitions=GroupRef("shared", ((0, 1),)),
            fields=(InputFieldPlacement(("tokens",)),),
        ),
    )
    with pytest.raises(ValueError, match="equal input_share"):
        resolve_training(
            registry,
            model=Model(
                "llama3", config={"preset": "tiny"}, initialize=Weights.random(seed=0)
            ),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer("adamw"),
            parallelism=parallelism,
            batch=BatchConfig(
                limits={
                    "token_capacity": 2048,
                    "max_sequence_length": 1024,
                    "max_sequences": 8,
                }
            ),
            memory=Memory(8, 16),
            workers=[WorkerSettings(input_share=3), WorkerSettings(input_share=1)],
        )


def test_select_hardware_mixed_gpus_explicit_and_cooperating_groups() -> None:
    chicago = HardwareNode(
        "chicago",
        "lab",
        (HardwareDevice("c-gpu-0", 0, "RTX 5090", 32 << 30, True),),
        128 << 30,
        128 << 30,
        driver="570.0",
    )
    tubingen = HardwareNode(
        "tubingen",
        "lab",
        (HardwareDevice("t-gpu-0", 0, "RTX 3090", 24 << 30, True),),
        128 << 30,
        128 << 30,
        driver="570.0",
    )
    mixed = HardwareInventory((chicago, tubingen))

    # Default automatic selection refuses mixed GPU types.
    with pytest.raises(HardwareSelectionError):
        select_hardware(mixed, ranks=2, device_bytes=16 << 30)

    # Explicit per-worker resources permit mixed GPUs and check per-rank budgets.
    sel = select_hardware(
        mixed,
        ranks=2,
        device_bytes=(28 << 30, 20 << 30),
        worker_resources=(
            Resources(node="chicago", gpu_type="RTX 5090"),
            Resources(node="tubingen", gpu_type="RTX 3090"),
        ),
    )
    assert [(w.node, w.device.gpu_type) for w in sel.workers] == [
        ("chicago", "RTX 5090"),
        ("tubingen", "RTX 3090"),
    ]
    assert len(sel.worker_resources) == 2
    assert sel.resources.gpu_type is None

    # Per-rank budget enforced: 3090 cannot hold 28 GiB.
    with pytest.raises(HardwareSelectionError, match="worker 1"):
        select_hardware(
            mixed,
            ranks=2,
            device_bytes=(20 << 30, 28 << 30),
            worker_resources=(
                Resources(node="chicago"),
                Resources(node="tubingen"),
            ),
        )

    # D18: Cooperating groups stay on one node when possible.
    node_a = HardwareNode(
        "node-a",
        "cluster",
        (
            HardwareDevice("a-0", 0, "H100", 80 << 30, True),
            HardwareDevice("a-1", 1, "H100", 80 << 30, True),
        ),
        512 << 30,
        512 << 30,
        driver="570.0",
    )
    node_b = HardwareNode(
        "node-b",
        "cluster",
        (
            HardwareDevice("b-0", 0, "H100", 80 << 30, True),
            HardwareDevice("b-1", 1, "H100", 80 << 30, True),
        ),
        512 << 30,
        512 << 30,
        driver="570.0",
    )
    sel_groups = select_hardware(
        HardwareInventory((node_a, node_b)),
        ranks=4,
        device_bytes=40 << 30,
        cooperating_groups=((0, 1), (2, 3)),
    )
    assert sel_groups.workers[0].node == sel_groups.workers[1].node
    assert sel_groups.workers[2].node == sel_groups.workers[3].node
    assert sel_groups.workers[0].node != sel_groups.workers[2].node


def test_resolve_worker_memories_sizes_each_gpu_individually() -> None:
    registry = load_registry(("localmotion-workloads",))
    setup = resolve_training(
        registry,
        model=Model(
            "llama3", config={"preset": "tiny"}, initialize=Weights.random(seed=0)
        ),
        objective=Objective("cross_entropy"),
        optimizer=Optimizer("adamw"),
        parallelism=Parallelism.from_dict(data_parallel(2)),
        batch=BatchConfig(
            limits={
                "token_capacity": 4096,
                "max_sequence_length": 1024,
                "max_sequences": 16,
            }
        ),
        memory=Memory(0, 0),
        workers=[
            WorkerSettings(memory=Memory(0, 0), input_share=3),
            WorkerSettings(memory=Memory(0, 0), input_share=1),
        ],
    )
    chicago = HardwareNode(
        "chicago",
        "lab",
        (HardwareDevice("c-0", 0, "RTX 5090", 32 << 30, True),),
        128 << 30,
        128 << 30,
        driver="570.0",
    )
    tubingen = HardwareNode(
        "tubingen",
        "lab",
        (HardwareDevice("t-0", 0, "RTX 3090", 24 << 30, True),),
        64 << 30,
        64 << 30,
        driver="570.0",
    )
    inv = HardwareInventory((chicago, tubingen))
    sel = select_hardware(
        inv,
        ranks=2,
        device_bytes=worker_device_request_bytes(setup.config, 2),
        worker_resources=(Resources(node="chicago"), Resources(node="tubingen")),
    )
    _, resolved_workers = resolve_worker_memories(setup.config, sel.workers, inv)
    # 5090 gets ~90% of 32 GiB (~28.8 GiB); 3090 gets ~90% of 24 GiB (~21.6 GiB).
    assert resolved_workers[0].memory.device_gib > 28.0
    assert 21.0 < resolved_workers[1].memory.device_gib < 22.0
    assert resolved_workers[0].memory.spill_gib > resolved_workers[1].memory.spill_gib


def _combine_host_worker(rank: int, rendezvous: str, out_path: str) -> None:
    import json

    import torch.distributed as dist

    from localmotion.communication.aggregation import combine_host
    from localmotion.communication.binding.groups import GroupBindings

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    bound = None
    try:
        bound = GroupBindings(
            identity="hetero-host",
            groups=[(0, 1)],
            rank_map={0: 0, 1: 1},
            topology={},
            backend="gloo",
            timeout=timedelta(seconds=30),
        )
        # Rank 0 = fast GPU (5090), Rank 1 = slower GPU (3090)
        rate = 50e9 if rank == 0 else 12e9
        hw_class = {"gpu": "RTX 5090"} if rank == 0 else {"gpu": "RTX 3090"}
        combined = combine_host(
            CommunicationInfo(rate, rate),
            bound,
            hardware_class=hw_class,
        )
        Path(out_path).write_text(
            json.dumps(
                {
                    "fetch": combined.fetch_bytes_per_second,
                    "per_rank": len(combined.metadata["per_rank"]),
                }
            )
        )
    finally:
        if bound is not None:
            bound.close()
        dist.destroy_process_group()


def test_combine_host_prices_each_hardware_class_separately(tmp_path: Path) -> None:
    import json

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    outs = [tmp_path / f"rank{r}.json" for r in range(2)]
    ctx = get_context("spawn")
    procs = [
        ctx.Process(target=_combine_host_worker, args=(r, rendezvous, str(outs[r])))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    r0 = json.loads(outs[0].read_text())
    r1 = json.loads(outs[1].read_text())
    assert r0["fetch"] == 50e9
    assert r1["fetch"] == 12e9
    assert r0["per_rank"] == 2 and r1["per_rank"] == 2


def test_profile_outliers_flags_slow_equivalent_member() -> None:
    def _make_source(rank: int, duration: float) -> object:
        prog = SimpleNamespace(
            bindings={
                "preparation_template": {
                    "id": f"t{rank}",
                    "binding": {"logical_rank": rank},
                }
            }
        )
        return SimpleNamespace(
            program=prog,
            task_profiles={
                "task_a": TaskProfile(
                    duration_seconds=duration,
                    workspace_bytes=0,
                    metadata={"duration_kind": "measured"},
                )
            },
        )

    s0 = _make_source(0, 0.010)
    s1 = _make_source(1, 0.0105)  # +5% -> within 10% tolerance
    s2 = _make_source(2, 0.013)  # +30% -> outlier
    outliers = profile_outliers(
        {"t0": s0, "t1": s1, "t2": s2},
        {"t0": "t0", "t1": "t0", "t2": "t0"},
        tolerance=0.10,
    )
    assert len(outliers) == 1
    assert outliers[0].rank == 2
    assert outliers[0].representative_rank == 0
    assert outliers[0].ratio == pytest.approx(1.3)
