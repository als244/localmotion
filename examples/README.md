# LocalMotion examples

Start with [Qwen3-30B-A3B pretraining](../docs/examples/qwen-pretraining.md). Each script runs one phase and passes its artifact to the next.

| Phase | Script | Output |
| --- | --- | --- |
| Build | [build.py](pretrain/qwen30b/build.py) | `builds.lm` |
| Measure | [measure.py](pretrain/qwen30b/measure.py) | `measurements.lm` |
| Plan | [plan.py](pretrain/qwen30b/plan.py) | `plans.lm` and `plans.html` |
| Execute | [execute.py](pretrain/qwen30b/execute.py) | Training updates and `traces/runtime.html` |

The [eight-GPU DP8/EP8 example](pretrain/qwen30b-combined/README.md) measures both layouts and executes the faster plan.
For two eight-GPU nodes, the [Qwen DP16 example](pretrain/qwen30b-dp16/README.md)
compares sharding across all 16 GPUs with two node-local replicas.

[GLM-5.3-Flash LoRA post-training](posttrain/glm53-flash-lora-dp8/README.md)
runs the same phases on eight H100s. Each rank processes one 32768-token
conversation per update, with loss on the assistant response.

For a single script that asks the service to coordinate all four phases, choose a [training demo](demos/README.md). The [corpus readers](data/text.py) load pretokenized documents, fixed windows or conversations. See [Data, batches and model inputs](../docs/python/data.md) for the on-disk formats and packing behavior.

## Advanced examples

- [Qwen build policies](advanced/qwen_build_policies.py) compares stage partitioning, axis chunking and graph-pair policies on one 128K-token sequence. [Advanced Build guide](../docs/python/advanced/build/index.md)
- [Offline planning](advanced/offline_sweep.py) compares memory budgets and transfer rates from one saved measurement. [Offline planning guide](../docs/python/advanced/offline-sweeps.md)
- [Checkpoint continuation](advanced/checkpoint_resume.py) trains Llama 3 with split updates, evaluates validation loss and saves the reference needed to resume at the next batch. [Training workflow](../docs/python/advanced/training-workflow.md)
- [Custom training extension](extensions/custom_training/README.md) registers a model, objective and optimizer in an installable package.
