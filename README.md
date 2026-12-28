<p align="center"><img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="360"></p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a> ·
  <a href="#install"><strong>Install</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="docs/benchmarks.md"><strong>Benchmarks</strong></a>
</p>

# LocalMotion

**How much GPU memory do you need for efficient training?** *A lot less than you might think!*

**What LocalMotion offers**

- **Higher training throughput** than other open-source frameworks, especially under tight GPU memory budgets.
- **Automated training parameterization.** The planner jointly optimizes microbatch size, parallelism, sharding, chunking, recomputation and data movement for your hardware. No manual tuning required.
- **Offline simulation.** Measure each unique training task once on your GPUs, then generate training plans and predict throughput across different GPU and host memory budgets.
- **Scalable training** from one GPU to multi-node clusters.
- **Support for custom PyTorch models** and optimized implementations of popular open-source models.

## Throughput vs. GPU memory

When pretraining Qwen3-30B-A3B on eight H100s, LocalMotion averaged **16,114 tokens/s/GPU at 20 GiB** over updates 2–6. That’s **98.4%** of the throughput measured at 75 GiB per GPU.

[![Qwen3-30B-A3B pretraining throughput per GPU versus peak GPU memory on eight H100s](docs/assets/frontier-qwen3-30b-8xh100.svg)](docs/assets/frontier-qwen3-30b-8xh100.svg)

[Memory sweep](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-8xh100-20gib/memory.html) · [20 GiB plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-8xh100-20gib/plans.html) · [20 GiB runtime trace](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-8xh100-20gib/runtime.html)

The single-GPU plots show Qwen3.5-9B full fine-tuning on the top row and Qwen3.5-35B-A3B LoRA below.

| H100 | RTX 5090 |
| :---: | :---: |
| [![Qwen3.5-9B full fine-tuning on one H100](docs/assets/frontier-qwen35-9b-h100.svg)](docs/assets/frontier-qwen35-9b-h100.svg) | [![Qwen3.5-9B full fine-tuning on one RTX 5090](docs/assets/frontier-qwen35-9b-rtx5090.svg)](docs/assets/frontier-qwen35-9b-rtx5090.svg) |
| [![Qwen3.5-35B-A3B LoRA on one H100](docs/assets/frontier-qwen35-35b-h100.svg)](docs/assets/frontier-qwen35-35b-h100.svg) | [![Qwen3.5-35B-A3B LoRA on one RTX 5090](docs/assets/frontier-qwen35-35b-rtx5090.svg)](docs/assets/frontier-qwen35-35b-rtx5090.svg) |

[Benchmarked workloads](docs/benchmarks.md)

## How LocalMotion works

LocalMotion compiles your PyTorch training step and measures compute, memory and communication costs on your hardware. The CPU planner uses those measurements to compare schedules and verify that the selected plan fits your GPU and host memory budgets.

![Workload and hardware constraints guide how LocalMotion schedules computation, memory use and communication.](docs/assets/resource-tradeoffs.svg)

[Run Build, Measure, Plan and Execute in Python](docs/python/build-measure-plan-execute.md) or [use the training client](docs/python/client.md) to have LocalMotion coordinate the phases and manage workers.

## Models

LocalMotion supports full fine-tuning, partial fine-tuning and LoRA training.

- **Built-in models** include Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, GLM-5.3, GLM-5.3-Flash, Inkling-2-Mini, Llama 3 and OLMoE.
- **Custom models** can be trained directly with your existing PyTorch module, optimizer and loss function.

[Supported models and checkpoints](docs/python/catalog.md#supported-models-and-checkpoints) · [Custom model guide](docs/python/advanced/writing-extensions.md)

## Install

Run setup on a Linux compute node with an NVIDIA driver and the CUDA toolkit (`nvcc`).

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
./scripts/setup.sh
source .venv/bin/activate
```

Setup installs the engine, training service, client and CPU planner. For a separate client or planning host, or an existing Conda environment, see the [installation guide](docs/install.md).

## Quickstart

Pretrain the Qwen3.5-0.8B text decoder from scratch on one GPU. The [example](examples/quickstart.py) fetches a small sample of FineWeb-Edu, compares two microbatch sizes and runs five updates with an 8 GiB GPU memory budget.

```bash
python -m examples.quickstart
```

Building and measuring can take several minutes before the first training update appears.

In `runs/quickstart/`, open `memory.html` to explore the throughput curve, then compare the predicted schedule in `plans.html` with the final update in `runtime.html`. The [quickstart guide](docs/quickstart.md) shows how to try other budgets without training again.

## Next steps

[Python walkthrough](docs/python/build-measure-plan-execute.md) · [Runnable examples](examples/README.md) · [Full documentation](https://localmotion.readthedocs.io/en/latest/)
