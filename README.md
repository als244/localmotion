<p align="center"><img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="360"></p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a> ·
  <a href="#install"><strong>Install</strong></a> ·
  <a href="docs/benchmarks.md"><strong>Benchmarks</strong></a>
</p>

# LocalMotion

**How much GPU memory do you need for efficient training?** A lot less than you might think.

- **High throughput under tight memory budgets.**
- **Automated training parameterization.** The planner jointly optimizes microbatch size, parallelism, sharding, chunking, recomputation and data movement for your hardware. No manual tuning required.
- **Offline simulation.** Predict throughput across GPU memory budgets before training.
- **Scalable** from one GPU to multi-node clusters.
- **Train custom models** or use optimized implementations of popular open-source models.

## Throughput vs. GPU memory

When pretraining Qwen3-30B-A3B on eight H100s, LocalMotion reached **16,114 tokens/s/GPU at 20 GiB**. That’s **98.4%** of the throughput measured at 75 GiB per GPU.

[![Qwen3-30B-A3B pretraining throughput per GPU versus peak GPU memory on eight H100s](docs/assets/frontier-qwen3-30b-8xh100.svg)](docs/assets/frontier-qwen3-30b-8xh100.svg)

The single-GPU plots show Qwen3.5-9B full fine-tuning on the top row and Qwen3.5-35B-A3B LoRA below.

| H100 | RTX 5090 |
| :---: | :---: |
| [![Qwen3.5-9B full fine-tuning on one H100](docs/assets/frontier-qwen35-9b-h100.svg)](docs/assets/frontier-qwen35-9b-h100.svg) | [![Qwen3.5-9B full fine-tuning on one RTX 5090](docs/assets/frontier-qwen35-9b-rtx5090.svg)](docs/assets/frontier-qwen35-9b-rtx5090.svg) |
| [![Qwen3.5-35B-A3B LoRA on one H100](docs/assets/frontier-qwen35-35b-h100.svg)](docs/assets/frontier-qwen35-35b-h100.svg) | [![Qwen3.5-35B-A3B LoRA on one RTX 5090](docs/assets/frontier-qwen35-35b-rtx5090.svg)](docs/assets/frontier-qwen35-35b-rtx5090.svg) |

Select a plot to enlarge it. [How we measured performance](docs/benchmarks.md#about-the-comparison-plots) · [Benchmarked workloads, plans and runtime traces](docs/benchmarks.md)

## How LocalMotion works

LocalMotion compiles your PyTorch training step and measures compute, memory and communication costs on your hardware. The CPU planner uses those measurements to compare schedules and verify that the selected plan fits your GPU and host memory budgets.

![Workload and hardware constraints guide how LocalMotion schedules computation, memory use and communication.](docs/assets/resource-tradeoffs.svg)

[Run Build, Measure, Plan and Execute in Python](docs/python/build-measure-plan-execute.md) or [use the training client](docs/python/client.md) to have LocalMotion coordinate the phases and manage workers.

## Models

For a custom PyTorch model, `localmotion.build_step` accepts your module, optimizer, loss and example inputs directly. You can also register the model in an extension package to train it through the client. See the [phase APIs](docs/python/phases.md) and [extension guide](docs/python/advanced/writing-extensions.md).

### Built-in models

LocalMotion supports full-parameter, partial-parameter, and LoRA training. The model links below are representative checkpoints for text training. [Architecture names and presets](docs/python/catalog.md#model-architectures)

| Family | Models |
| --- | --- |
| Inkling | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| GLM | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)<br>[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| Qwen | **Qwen4** [35B-A3B](packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md)<br>**Qwen3.8** [27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [2.4T-A95B-FP8 LoRA example](examples/pipeline/qwen38_2p4t/README.md)<br>**Qwen3.6** [27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)<br>**Qwen3.5** [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [27B](https://huggingface.co/Qwen/Qwen3.5-27B)<br>**Qwen3.5 MoE** [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) · [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) · [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)<br>**Qwen3** [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [4B](https://huggingface.co/Qwen/Qwen3-4B) · [8B](https://huggingface.co/Qwen/Qwen3-8B) · [14B](https://huggingface.co/Qwen/Qwen3-14B) · [32B](https://huggingface.co/Qwen/Qwen3-32B)<br>**Qwen3 MoE** [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) |
| OLMoE | [OLMoE-1B-7B-0125](https://huggingface.co/allenai/OLMoE-1B-7B-0125) |
| Llama 3 | **Llama 3.2** [1B](https://huggingface.co/meta-llama/Llama-3.2-1B) · [3B](https://huggingface.co/meta-llama/Llama-3.2-3B)<br>**Llama 3.1** [8B](https://huggingface.co/meta-llama/Llama-3.1-8B) · [70B](https://huggingface.co/meta-llama/Llama-3.1-70B) · [405B](https://huggingface.co/meta-llama/Llama-3.1-405B) |

## Install

Run setup on a Linux compute node with an NVIDIA driver and the CUDA toolkit (`nvcc`).

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
./scripts/setup.sh
source .venv/bin/activate
```

Setup installs the engine, training service, client and CPU planner. For a separate client or planning host, or an existing Conda environment, see the [installation guide](docs/install.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Documentation (Read the Docs)](https://localmotion.readthedocs.io/en/latest/) | Hosted user guides and Python API reference |
| [Installation](docs/install.md) | GPU training, client and CPU planner setup |
| [LocalMotion Pipeline](docs/python/phases.md) | Phase inputs, outputs and public APIs |
| [Context parallelism](docs/python/advanced/build/context-parallelism.md) | Split text and multimodal packs across GPUs and combine with data or expert parallelism |
| [Client guide](docs/python/client.md) | [Start a training service](docs/python/client.md#start-the-service), submit updates, validate batches and save checkpoints |
| [Multimodal inputs](docs/python/data.md#ordered-messages-with-images-and-video) | Check model support, combine text, images and video in messages, and size batches |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable examples](examples/README.md) | Qwen and GLM pipeline scripts, training client recipes, advanced workflows, and a custom extension |
| [Model catalog](docs/python/catalog.md) | Supported architectures and checkpoints, LoRA, and training objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
