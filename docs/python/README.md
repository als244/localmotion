# Python guides and API

## Guides

Run the [quickstart](../quickstart.md) to pretrain Qwen3.5-0.8B locally.
See [LocalMotion Pipeline](phases.md) for phase APIs and their inputs and
outputs, or follow [Qwen pretraining](../examples/qwen-pretraining.md) to
build, measure, plan and execute a distributed run in Python.

| Goal | Guide |
| --- | --- |
| Work with a custom PyTorch training step | [Phase APIs](phases.md#working-with-individual-programs) |
| Describe custom inputs or prepare a training batch | [Data, batches and model inputs](data.md) |
| Train through the public service | [Client workflow](client.md) |
| Run an editable training example | [Standalone demos](../../examples/client/README.md) |
| Split updates, evaluate and resume from a checkpoint | [Training workflow](advanced/training-workflow.md) |
| Distribute batches, experts and long sequences across GPUs | [Parallelism](advanced/build/parallelism.md) |
| Specify stage policies or trainable parameters | [Advanced Build](advanced/build/index.md) |
| Compare budgets, recomputation and schedule variants | [Advanced Plan](advanced/planning.md) |
| Tune, inspect or extend the system | [Advanced guides](advanced/README.md) |
| Register a custom model, objective or optimizer | [Component hooks](advanced/components.md) |

`ServiceClient` describes and creates a run. `TrainingClient` submits batches to ready workers. The service can coordinate all four phases for client applications. Direct phase entry points are available from
`localmotion`, with PyTorch policies in `localmotion.pytorch`.

## API reference

Generated from the docstrings, these pages give every public object's purpose,
arguments, results and errors. Start with a guide above for the order of calls
and a complete example.

| Package | Reference |
| --- | --- |
| `localmotion`, the engine and service | [Engine reference](../reference/engine/index.rst) |
| `localmotion_client`, the training client | [Client reference](../reference/client/index.rst) |
| `localmotion_client.extensions`, the records an extension declares | [Writing extensions](../reference/client/extensions.rst) |
