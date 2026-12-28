# LocalMotion documentation

## Start here

1. Follow [Build, measure, plan, execute](python/build-measure-plan-execute.md) for an introduction in Python. The [pipeline reference](python/phases.md) lists phase inputs and outputs.
2. [Install LocalMotion](install.md).
3. Follow [Qwen3-30B-A3B pretraining](examples/qwen-pretraining.md) to compare microbatch sizes and train on eight GPUs.
4. Explore [benchmarked workloads](benchmarks.md) with memory sweeps, predicted schedules and runtime traces.

## User guides

- [Data, batches and model inputs](python/data.md) covers custom schemas, corpus preparation, packing and routing a global batch to workers.
- [Context parallelism](python/advanced/build/context-parallelism.md) covers sharing packed documents across GPUs, sizing microbatches and combining CP with data or expert parallelism.
- [Client workflow](python/client.md) walks through service startup and fine-tuning Qwen3.5-9B in Python.
- [Multimodal inputs](python/data.md#ordered-messages-with-images-and-video) covers supported models, image and video messages, decoder capacity and answer supervision.
- [Text training examples](examples/client-training.md) cover corpus preparation and fine-tuning with the client.
- [Models, optimizers and objectives](python/catalog.md): built-in architectures, LoRA, freezing, and combined objectives.
- [Examples](examples/README.md): Python training demos, phase scripts and advanced examples.
- [Advanced Phase Guide](python/advanced/phase-guide.rst) groups [Advanced Build](python/advanced/build/index.md) and [Advanced Plan](python/advanced/planning.md).
- [Advanced guides](python/advanced/README.md) include custom extensions, deployment and diagnostics.

## Reference & internals

- [Python guides and API reference](python/README.md)
- [Engine architecture](architecture/README.md)
- [C API](c/README.md)
- [Development](development/README.md)
- [Optional integrations](integrations/README.md)
