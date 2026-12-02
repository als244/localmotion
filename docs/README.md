# LocalMotion documentation

## Start here

1. Read [Build, profile, plan and execute](python/phases.md) for the inputs, outputs and hardware each phase uses.
2. [Install LocalMotion](install.md) for the phases you will run on each machine.
3. Follow [Qwen3-30B-A3B pretraining](examples/qwen-pretraining.md) to pass the build, measurements and plans between allocations.

## User guides

- [Data, batches and model inputs](python/data.md) covers custom schemas, corpus preparation, packing and routing a global batch to workers.
- [Training client quickstart](python/client-quickstart.md) walks through service startup and fine-tuning Qwen3.5-9B in Python.
- [Client API](python/client.md): connecting, creating runs, inspecting plans, stepping, and saving/resuming checkpoints.
- [Text training examples](examples/client-training.md) cover corpus preparation and fine-tuning with the client.
- [Models, optimizers and objectives](python/catalog.md): built-in architectures, LoRA, freezing, and combined objectives.
- [Examples](examples/README.md): standalone demos, CLI training apps, and direct engine workflows.
- [Advanced Build](python/advanced/build/index.md) covers parallelism, trainability, stage partitioning, chunking and graph-pair policies.
- [Advanced Plan](python/advanced/planning.md) covers budgets, transfer rates, scheduling, recomputation and replay by name.
- [Advanced guides](python/advanced/README.md) include custom extensions, deployment and diagnostics.

## Reference & internals

- [Python guides and API reference](python/README.md)
- [Engine architecture](architecture/README.md)
- [C API](c/README.md)
- [Development](development/README.md)
- [Optional integrations](integrations/README.md)
