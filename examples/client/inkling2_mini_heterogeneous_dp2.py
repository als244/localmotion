"""Fine-tune Inkling-2-Mini LoRA across two heterogeneous nodes (128K tokens/step).

Start the coordinating service with ``Allocation.controller()`` and one
``NodeDaemon`` per GPU host (see ``docs/python/advanced/deployment.md``), then run:

    python -m examples.client.inkling2_mini_heterogeneous_dp2 \\
        --url https://service-host:8443 --nodes fast-node slow-node
"""

import json
from itertools import repeat

from examples.data.text import TokenBatches
from localmotion_client import (
    SSH,
    BatchConfig,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    Parallelism,
    Resources,
    ServiceClient,
    WorkerSettings,
)
from localmotion_client.display import CommandTable
from localmotion_client.parallelism import InputPlacement
from localmotion_client.text import text_batch_statistics, text_build_candidates

from ._options import arguments


def _select_nodes(
    service: ServiceClient, requested: list[str] | None
) -> tuple[str, str]:
    if requested is not None:
        return requested[0], requested[1]
    hardware = service.list_hardware().result()
    eligible = [node for node in hardware.nodes if node.devices]
    if len(eligible) < 2:
        raise RuntimeError(
            "Expected at least two registered GPU nodes; pass --nodes NODE_A NODE_B "
            "or start two NodeDaemon processes."
        )
    ordered = sorted(
        eligible,
        key=lambda node: max(device.capacity_bytes for device in node.devices),
        reverse=True,
    )
    return ordered[0].id, ordered[1].id


def main():
    options = arguments(
        "inkling2_mini_heterogeneous_dp2",
        "fineweb-inkling",
        checkpoint="thinkingmachines/Inkling-2-Mini",
        nodes=2,
    )
    data = TokenBatches(options.data, sequence_length=8192, sequences_per_step=16)
    batches = repeat(data[0]) if options.repeat_first_batch else iter(data)
    service = (
        ServiceClient(options.url)
        if options.url
        else ServiceClient(ssh=SSH(options.host, options.port))
    )
    with service:
        fast_node, slow_node = _select_nodes(service, options.nodes)
        creation = service.create_training_client(
            model=Model.from_pretrained(
                options.checkpoint, lora=LoRA(rank=32, alpha=32)
            ),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer(
                "adamw",
                precision={
                    "gradient_dtype": "float32",
                    "master_dtype": "float32",
                    "opt_state_dtype": "float32",
                },
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 131072,
                    "max_sequence_length": 8192,
                    "max_sequences": 16,
                }
            ),
            workers=[
                WorkerSettings(
                    resources=Resources(node=fast_node),
                    memory=Memory(device_gib=28, spill_gib=96),
                    input_share=3.0,
                ),
                WorkerSettings(
                    resources=Resources(node=slow_node),
                    memory=Memory(device_gib=20, spill_gib=80),
                    input_share=1.0,
                ),
            ],
            build_candidates=text_build_candidates(
                parallelism=[
                    Parallelism.dp(
                        num_replicas=2,
                        compute_weights="replicated",
                        gradients="replicated",
                        optimizer="replicated",
                        inputs=InputPlacement.independent(2),
                    )
                ],
                microbatch_tokens=[16384],
            ),
            operations={"step": ["metrics"]},
            progress=True,
        )
        (options.output / "run.json").write_text(
            json.dumps(
                {"session_id": creation.session_id, "run_id": creation.run_id}, indent=2
            )
            + "\n"
        )
        training = creation.result()
        try:
            training.plans.report().result().download(
                options.output / "plans.html"
            ).result()
            training.plans.download(options.output / "plans.lm").result()
            (options.output / "training-config.json").write_text(
                json.dumps(training.get_config().to_dict(), indent=2) + "\n"
            )
            table = CommandTable()
            results, pending = [], None
            for step in range(1, options.steps + 1):
                batch = next(batches)
                validation = training.validate_batch(batch).result()
                following = training.step(
                    batch, optim={"lr": 1e-4}, runtime_trace=step == options.steps
                )
                table.track(
                    "step",
                    following,
                    batch=text_batch_statistics(batch),
                    planned_seconds=validation.estimated_seconds,
                )
                if pending is not None:
                    results.append(pending.result())
                pending = following
            results.append(pending.result())
            for rank, trace in enumerate(results[-1].traces):
                name = "runtime.html" if rank == 0 else f"runtime-rank{rank}.html"
                trace.download_report(options.output / "traces" / name).result()
            (options.output / "results.json").write_text(
                json.dumps([r.record.to_dict() for r in results], indent=2) + "\n"
            )
        finally:
            training.close().result()
    print(f"Reports and saved Plans: {options.output.resolve()}")


if __name__ == "__main__":
    main()
