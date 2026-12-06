"""Independent build, measurement, communication and CPU planning processes."""

import sys
from pathlib import Path


def build(path, kind, ownership="sharded"):
    if ownership == "regions":
        from engine_tests.execution._distributed_regions import build as regions

        return regions(path, kind)

    import torch

    from engine_tests.execution._distributed_fixture import (
        Network,
        objective,
        oracle,
    )
    from localmotion import (
        Parallelism,
        build_forward,
        build_forward_backward,
        build_step,
    )

    masters = ownership in {"sharded", "fp16", "whole"}
    dtype = (
        torch.float16
        if ownership == "fp16"
        else (torch.bfloat16 if kind == "step" else torch.float32)
    )
    fixture = oracle(kind, dtype) if masters else None
    template = Network(dtype=dtype, device="meta")
    parallelism = Parallelism.dp(
        ranks_per_replica=2, **({} if ownership == "whole" else {"min_shard_bytes": 0})
    )
    if ownership in {"fp8", "fp8_cutoff"}:
        from engine_tests.execution import _fp8_fixture as quantized

        cutoff = 1024 if ownership == "fp8_cutoff" else 0
        fixture = quantized.oracle(min_shard_bytes=cutoff)
        template = quantized.Network(device="meta")
        parallelism = Parallelism.dp(ranks_per_replica=2, min_shard_bytes=cutoff)
        objective = quantized.objective
    elif not masters:
        from engine_tests.execution import _ownership_fixture as case

        assert kind == "step"
        fixture, template = case.oracle(ownership), case.Network(device="meta")
        objective, parallelism = case.objective, case.parallelism(ownership)
    args, kwargs = fixture["examples"][0][0]
    common = dict(
        example_args=args,
        parallelism=parallelism,
        partition="auto",
    )
    if kind == "forward":
        program = build_forward(template, **common)
    else:
        common.update(
            example_kwargs=kwargs,
            objective=objective,
            num_examples=2,
            grad_dtype=torch.float32,
        )
        if kind == "step":
            optimizer = torch.optim.AdamW(
                template.parameters(), lr=0.001, foreach=False
            )
            if ownership == "matrix":
                from engine_tests.execution.optimizers.matrix import (
                    MatrixNormalizedMomentum,
                )

                optimizer = MatrixNormalizedMomentum(template.parameters())
            elif ownership in {"diagnostics", "fp16"}:
                from mlops.optim import AdamW

                from engine_tests.execution.optimizers.reference import (
                    optimizer_controls,
                )

                optimizer = AdamW(
                    template.parameters(),
                    lr=torch.tensor(0.001),
                    gradient_dtype=torch.float32,
                    opt_state_dtype=torch.float32,
                )
                for expected in fixture["expected"]:
                    states = (
                        expected["states"]
                        if "states" in expected
                        else [expected["state"]]
                    )
                    for state in states:
                        state.update(optimizer_controls(optimizer))
                        for name in state:
                            if name.endswith(".step"):
                                state[name] = state[name].to(torch.int64)
            program = build_step(
                template,
                optimizer=optimizer,
                master_dtype=torch.float32 if masters else None,
                **common,
            )
        else:
            program = build_forward_backward(template, **common)
    program.save(path / "program.lm")
    torch.save(fixture, path / "oracle.pt")
    if kind == "step":
        build_forward(
            template,
            example_args=args,
            forward_fn=(None if masters else lambda model, x: model.predict(x)),
            parallelism=common["parallelism"],
            partition="auto",
        ).save(path / "evaluation-program.lm")
    assert not torch.distributed.is_initialized()


def measure(path):
    from localmotion import Program, apply_measurements, measure_computation

    for prefix in ("", "evaluation-"):
        archive = path / f"{prefix}program.lm"
        if archive.exists():
            program = Program.load(archive)
            measurements = measure_computation(
                program, warmup_seconds=0.001, measure_seconds=0.002
            )
            apply_measurements(program, measurements).save(
                path / f"{prefix}measured.lm"
            )


def communicate(path):
    import os
    from datetime import timedelta

    import torch.distributed as dist

    from engine_tests.spill_pool import spill_pool
    from localmotion import Program, measure_communication

    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        info = measure_communication(
            program=Program.load(path / "program.lm"),
            rank_map={0: 1, 1: 0},
            device=f"cuda:{os.environ['LOCAL_RANK']}",
            sizes_bytes=(1024, 1 << 20),
            warmup_seconds=0.003,
            measure_seconds=0.006,
            spill=spill_pool(64 << 20),
        )
        if dist.get_rank() == 0:
            info.save(path / "communication.lm")
            print(
                "Measured communication:",
                info.fixed_device_bytes,
                "fixed bytes",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def select_variants(measured, variant):
    from dataclasses import replace

    bindings = dict(measured.program.bindings)
    inventories = bindings["training_templates"]
    assert all(len(inventory) > 1 for inventory in inventories)
    # The terminal forward must save its outputs. Earlier stages exercise the
    # requested variant, including real recomputation in the recompute cases.
    bindings["training_templates"] = [
        [
            [
                form
                for form in stage
                if form["variant"]
                == ("save" if index == len(inventory) - 1 else variant)
            ]
            for index, stage in enumerate(inventory)
        ]
        for inventory in inventories
    ]
    return replace(measured, program=replace(measured.program, bindings=bindings))


def plan(path, variant="auto", memory_policy="default"):
    from localmotion import (
        CommunicationInfo,
        MeasuredProgram,
        MemoryBudgets,
        plan_program,
    )

    info = CommunicationInfo.load(path / "communication.lm")
    assert memory_policy in {"default", "gradient_spill"}
    for prefix in ("", "evaluation-"):
        archive = path / f"{prefix}measured.lm"
        if archive.exists():
            measured = MeasuredProgram.load(archive)
            if prefix == "" and variant != "auto":
                measured = select_variants(measured, variant)
            result = plan_program(
                measured,
                memory_budgets=MemoryBudgets(4 << 30, 64 << 20),
                communication_info=info,
                optimizer_ordering="tail"
                if variant == "recompute"
                else "stage_interleaved",
            )
            assert not result.simulation_only_reasons, result.simulation_only_reasons
            if prefix == "" and variant == "recompute":
                assert "recompute" in {choice.option_id for choice in result.selections}
            if prefix == "" and memory_policy == "gradient_spill":
                from engine_tests.execution._distributed_spill import (
                    constrain_gradient_memory,
                )

                assert variant == "recompute"
                result = constrain_gradient_memory(measured, info, result, path)
            result.save(path / f"{prefix}plan.lm")
    assert "torch" not in sys.modules, "planning imported PyTorch"


if __name__ == "__main__":
    phase, directory, *extra = sys.argv[1:]
    globals()[phase](Path(directory), *extra)
