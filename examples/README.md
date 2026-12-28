# LocalMotion examples

Run `python -m examples.quickstart` from the repository root to pretrain Qwen3.5-0.8B on FineWeb-Edu. See the [quickstart guide](../docs/quickstart.md) and [Python script](quickstart.py).

## Pipeline

Run Build, Measure and Plan separately, then use Execute in examples that
include training. The scripts pass `builds.lm`, `measurements.lm` and
`plans.lm` between phases.

| Workload | What it shows |
| --- | --- |
| [Qwen3-30B-A3B pretraining](pipeline/qwen30b/README.md) | Fixed-length FineWeb-Edu batches, microbatch search and eight- or sixteen-rank layout comparisons |
| [Qwen3.5-397B-A17B full fine-tuning](pipeline/qwen35_397b/README.md) | Compare DP32 and four EP8 groups, then train on 32 GPUs at 32 and 64 GiB per GPU |
| [Qwen3.6-35B-A3B full fine-tuning](pipeline/qwen36_35b/README.md) | Compare DP8 and EP8 with one 128K sequence per GPU and BF16 AdamW with stochastic rounding |
| [Qwen3.8-2.4T-A95B-FP8 LoRA](pipeline/qwen38_2p4t/README.md) | Train rank-32 adapters with one 32K sequence per GPU and compare DP32 with four EP8 groups |
| [GLM-5.3-Flash LoRA fine-tuning](pipeline/glm53_flash/README.md) | Loading a pretrained model, assistant-only supervision on 32K conversations and exporting trained adapters |
| [Qwen4-35B-A3B fine-tuning](pipeline/qwen4/README.md) | Rank-32 LoRA at 64K, 200K or 256K, last two blocks at 64K or 128K, or full fine-tuning on eight GPUs at 8K, 128K or 1M |

## Training client

The [client recipes](client/README.md) let the service coordinate the pipeline.
They cover full-parameter tuning, LoRA, heterogeneous workers and replaying a saved
plan. For images and video, see [Qwen4 multimodal training](../docs/examples/qwen4-multimodal.md) and the [client script](client/qwen4_multimodal.py). The [data loaders](data/text.py) handle token streams, documents and conversations.

## Advanced examples

- [Qwen build policies](advanced/qwen_build_policies.py) compares stage partitioning, axis chunking and retention policies.
- [Offline planning](advanced/offline_sweep.py) compares memory budgets and transfer rates using saved measurements.
- [Checkpoint continuation](advanced/checkpoint_resume.py) accumulates gradients, evaluates and resumes training.
- [Custom training extension](extensions/custom_training/README.md) registers a model, objective and optimizer in an installable package.
