"""Exercise the planned sharded update and the next fetch in real Gloo groups."""

from dataclasses import replace
from datetime import timedelta
from math import prod
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from engine_tests.checkpoint.test_distributed_reconstruction import HostExecutor
from engine_tests.offline._communication import estimated_communication
from localmotion import (
    MemoryBudgets,
    Parallelism,
    ParameterStorage,
    Plan,
    apply_measurements,
    build_step,
    load_checkpoint,
    measure_computation,
    plan_program,
    save_checkpoint,
)
from localmotion.communication.binding.groups import GroupBindings
from localmotion.communication.requests import CollectiveRequest
from localmotion.communication.task import PackedCollective
from localmotion.execution.tensors import tensor_entries
from localmotion.parallelism.views import owned_view_offsets
from localmotion_client.parallelism import expert_parallel


def _restart(program, groups, path, resident, owner, optimizer):
    def buffers(executor):
        return {
            name: executor.values[executor.storage.aliases[obj]]
            for name, obj, _ in tensor_entries(executor.storage)
        }

    worker = SimpleNamespace(groups=groups)
    executor = HostExecutor(program, worker)
    persistent = buffers(executor)
    persistent["weight"].copy_(resident)
    persistent["master.weight"].copy_(owner.detach())
    for field, value in optimizer.state[owner].items():
        persistent[f"optimizer.weight.{field}"].copy_(value)
    save_checkpoint(executor, path, chunk_bytes=11)
    restored = HostExecutor(program, worker)
    load_checkpoint(restored, path, chunk_bytes=13)
    persistent = buffers(restored)
    new_owner = nn.Parameter(persistent["master.weight"].clone())
    new_optimizer = torch.optim.AdamW([new_owner], lr=0.03, foreach=False)
    new_optimizer.state[new_owner] = {
        field: persistent[f"optimizer.weight.{field}"].reshape_as(value).clone()
        for field, value in optimizer.state[owner].items()
    }
    return persistent["weight"].clone(), new_owner, new_optimizer


def _updates(rank, directory, world):
    dist.init_process_group(
        "gloo",
        init_method=(directory / "group").as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    groups = None
    try:
        plan = Plan.load(directory / "plan.lm")
        program = plan.program
        offsets = owned_view_offsets(program, rank)
        weight, master = torch.bfloat16, torch.float32
        shard = next(iter(program.bindings["weight_shards"].values()), None)
        forms = program.bindings["collective_tasks"]
        members = {group for form in forms.values() for group in form["groups"]}
        if shard:
            members.update(shard["groups"])
        groups = GroupBindings(
            identity=program.digest,
            groups=tuple(members),
            rank_map={r: r for r in range(world)},
            topology={},
            backend="gloo",
        )

        def collective(operation, family, size, dtype, inplace=False):
            members = next(g for g in family if rank in g)
            request = CollectiveRequest(operation, members, size, str(dtype), inplace)
            return PackedCollective(
                request, groups.for_members(members)
            ), members.index(rank)

        reductions = [t for t in program.tasks if t.phase == "gradient_communication"]
        publications = [t for t in program.tasks if t.phase == "weight_communication"]
        assert len(reductions) == len(publications) == 1

        def for_task(task):
            form = program.bindings["collective_tasks"][task.measurement_id]
            return collective(
                form["operation"],
                form["groups"],
                form["tensor_bytes"],
                getattr(torch, form["dtype"].split(".")[-1]),
                form.get("inplace", False),
            )

        reduce, _ = for_task(reductions[0])
        publish, _ = for_task(publications[0])
        src, dst = publications[0].inputs
        (parameter,) = program.bindings["parameter_ownership"]
        elements = prod(parameter["local_shape"])
        peers = next(g for g in parameter["copy_groups"] if rank in g)
        padded = reduce.request.elements
        size = padded // len(reduce.request.ranks)
        fetch, holder, held = None, 0, padded
        if shard:
            fetch, holder = collective(
                "all_gather", shard["groups"], shard["padded_bytes"], weight, True
            )
            held = shard["shard_bytes"] // weight.itemsize
        offset = offsets[src]
        assert offsets.get(dst, 0) == holder * held
        reference = nn.Parameter(torch.linspace(-0.8, 1.2, elements) + peers[0])
        owner = nn.Parameter(
            nn.functional.pad(reference.detach(), (0, padded - elements))
            .narrow(0, offset, size)
            .clone()
        )
        optimizer = torch.optim.AdamW([owner], lr=0.03, foreach=False)
        oracle = torch.optim.AdamW([reference], lr=0.03, foreach=False)
        resident = nn.functional.pad(
            reference.detach().to(weight), (0, padded - elements)
        )[holder * held : (holder + 1) * held].clone()
        for step in range(3):
            full = torch.full((padded,), float("nan"), dtype=weight)
            local = full.narrow(0, holder * held, held)
            local.copy_(resident)
            if fetch is not None:
                fetch(local, full)
            torch.testing.assert_close(
                full[:elements], reference.to(weight), rtol=0, atol=0
            )
            inputs = torch.arange(elements, dtype=master) / 64 + step
            gradient = nn.functional.pad(inputs + rank, (0, padded - elements))
            (owner.grad,) = reduce(gradient)
            reference.grad = sum(inputs + i for i in peers)
            optimizer.step()
            oracle.step()
            owned = full.narrow(0, offset, size)
            owned.copy_(owner.detach())
            publish(owned, local)
            resident = local.clone()
            n = max(0, min(elements - offset, size))
            torch.testing.assert_close(
                owner[:n], reference[offset : offset + n], rtol=1e-6, atol=1e-7
            )
            for field in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    optimizer.state[owner][field][:n],
                    oracle.state[reference][field][offset : offset + n],
                )
            n = max(0, min(elements - holder * held, held))
            torch.testing.assert_close(
                resident[:n],
                reference[holder * held : holder * held + n].to(weight),
                rtol=0,
                atol=0,
            )
            if step == 0:
                resident, owner, optimizer = _restart(
                    program,
                    groups,
                    directory / f"rank-{rank}.lm",
                    resident,
                    owner,
                    optimizer,
                )
    finally:
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("world", "experts"),
    [
        (4, False),
        pytest.param(16, False, marks=pytest.mark.slow, id="dp16"),
        pytest.param(16, True, marks=pytest.mark.slow, id="two-ep8"),
    ],
)
def test_publication_checkpoint_and_next_fetch(tmp_path, world, experts):
    if not torch.cuda.is_available():
        pytest.skip("compiling and measuring the optimizer requires CUDA")
    nodes = (tuple(range(world // 2)), tuple(range(world // 2, world)))
    owners = tuple(r for pair in zip(*nodes, strict=True) for r in pair)
    spec = (
        expert_parallel(world, ranks_per_expert_group=8, experts=["weight"])
        if experts
        else Parallelism(
            ranks_per_replica=world,
            groups={"owners": (owners,), "nodes": nodes},
            default_parameter_storage=ParameterStorage(
                group="owners",
                compute_weight_group="nodes",
                compute_weights="sharded",
                gradients="sharded",
                optimizer="sharded",
            ),
        )
    )
    model = nn.Linear(
        7, 16 if experts else 5, bias=False, device="meta", dtype=torch.bfloat16
    )
    program = build_step(
        model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False),
        master_dtype=torch.float32,
        grad_dtype=torch.float32,
        objective=lambda m, x: m(x).float().square().mean(),
        example_args=(torch.empty(3, 7, dtype=torch.bfloat16),),
        partition="whole",
        parallelism=spec,
    )
    measured = apply_measurements(
        program,
        measure_computation(program, warmup_seconds=0.001, measure_seconds=0.002),
    )
    communication = replace(
        estimated_communication(program, topology={"a": nodes[0], "b": nodes[1]}),
        scale_out_bytes_per_second=20e9,
        scale_out_latency_seconds=5e-6,
    )
    plan = plan_program(
        measured,
        memory_budgets=MemoryBudgets(measured.fixed_device_bytes + (8 << 20), 8 << 20),
        communication_info=communication,
    )
    plan.save(tmp_path / "plan.lm")
    torch.multiprocessing.spawn(_updates, args=(tmp_path, world), nprocs=world)
