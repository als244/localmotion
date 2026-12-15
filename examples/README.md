# LocalMotion examples

## Pipeline

Each workload has a Build, Measure, Plan and Execute script. The scripts pass
`builds.lm`, `measurements.lm` and `plans.lm` between phases.

| Workload | What it shows |
| --- | --- |
| [Qwen3-30B-A3B pretraining](pipeline/qwen30b/README.md) | Fixed-length FineWeb-Edu batches, microbatch search and eight- or sixteen-rank layout comparisons |
| [GLM-5.3-Flash LoRA fine-tuning](pipeline/glm53_flash/README.md) | Loading a pretrained model, assistant-only supervision on 32K conversations and exporting trained adapters |
| [Qwen4-35B-A3B fine-tuning](pipeline/qwen4/README.md) | One FineWeb-Edu sequence per update with rank-32 LoRA at 64K, 200K or 256K, or training the last two decoder blocks at 64K or 128K |

## Training client

The [client recipes](client/README.md) let the service coordinate the pipeline.
They cover full-parameter tuning, LoRA, heterogeneous workers and replaying a saved
plan. For images and video, see [Qwen4 multimodal training](../docs/examples/qwen4-multimodal.md) and the [client script](client/qwen4_multimodal.py). The [data loaders](data/text.py) handle token streams, documents and conversations.

## Advanced examples

- [Qwen build policies](advanced/qwen_build_policies.py) compares stage partitioning, axis chunking and retention policies.
- [Offline planning](advanced/offline_sweep.py) compares memory budgets and transfer rates using saved measurements.
- [Checkpoint continuation](advanced/checkpoint_resume.py) accumulates gradients, evaluates and resumes training.
- [Custom training extension](extensions/custom_training/README.md) registers a model, objective and optimizer in an installable package.
