# Examples

Start with the [Qwen3.5-0.8B quickstart](../quickstart.md) to run the entire pipeline locally in one command.

For a distributed example, follow [Qwen3-30B-A3B pretraining on eight GPUs](qwen-pretraining.md).
Its four scripts build the workload, measure it on the training GPUs, plan on
CPU and execute a traced update from the saved plans. The
[GLM-5.3-Flash LoRA pipeline](../../examples/pipeline/glm53_flash/README.md)
uses the same phases with assistant-only supervision on LongCite.

## Training through the service

The service can coordinate the pipeline and manage workers for a client script. Each demo keeps its model, batch limits and memory budget
visible and saves predicted and measured HTML reports.

| Task | Example |
| --- | --- |
| Train Qwen4 LoRA on images, video and text | [Size and run an 8K update](qwen4-multimodal.md) |
| Prepare data and fine-tune | [Text training](client-training.md) |
| Fine-tune the looped Inkling-2-Mini model with LoRA | [65,536-token text updates](client-training.md#fine-tune-inkling-2-mini-on-text) |
| Run full-parameter tuning, LoRA or distributed pretraining | [Standalone demos](../../examples/client/README.md) |
| Accumulate gradients, evaluate and resume | [Training workflow](../python/advanced/training-workflow.md) and [runnable Llama example](../../examples/advanced/checkpoint_resume.py) |
| Train long contexts with computation chunks | [Long-context LoRA](../python/advanced/long-context.md) |
| Compare hypothetical budgets or transfer speeds locally | [Offline sweeps](../python/advanced/offline-sweeps.md) |
| Supply a model, objective or optimizer | [Writing extensions](../python/advanced/writing-extensions.md) |

The [catalog](../python/catalog.md) lists built-in models, optimizers and objectives.

## Direct engine examples

These examples call the build, measure, plan and execute APIs directly:

- [Forward-only execution](forward-only.md): prediction and evaluation Plans.
- [Replan on CPU from saved measurements](reusable-planning.md).
- [Custom partitioning](custom-partitioning.md): control capture boundaries.
- Compare the built-in [axis chunking](../python/advanced/build/chunking.md) and [graph-pair policies](../python/advanced/build/stage-policies.md) on Qwen3-30B-A3B with one 128K-token sequence.
- [Diagnostics](diagnostics.md): compare simulated and measured timelines.

Build and measurement need a representative GPU. Artifact inspection, planning and
reports work on CPU. Direct execution uses rank-local inputs and creates Executor
in a fresh worker before device allocations. The service manages those workers
and input delivery for public-client applications.
