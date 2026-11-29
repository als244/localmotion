# LocalMotion documentation

## Start here

1. [Install LocalMotion](install.md) on your compute node(s) (and optionally a separate client or CPU-only planner).
2. Run the [Quickstart](../README.md#start-the-service) or prepare datasets in [Text training examples](examples/client-training.md).

## User guides

- [Client API](python/client.md): connecting, creating runs, inspecting plans, stepping, and saving/resuming checkpoints.
- [Models, optimizers and objectives](python/catalog.md): built-in architectures, LoRA, freezing, and combined objectives.
- [Examples](examples/README.md): standalone demos, CLI training apps, and direct engine workflows.
- [Advanced usage](python/advanced/README.md): preparation tuning, split updates, long context, offline sweeps, custom extensions, and diagnostics.

## Reference & internals

- [Python guides and API reference](python/README.md)
- [Engine architecture](architecture/README.md)
- [C API](c/README.md)
- [Development](development/README.md)
- [Optional integrations](integrations/README.md)
