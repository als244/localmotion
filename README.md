<p align="center">
  <img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="440">
</p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a>
</p>

# LocalMotion

**High-throughput large model, long-context training under strict memory budgets.**

LocalMotion compiles PyTorch training steps, measures compute, memory, and communication costs, and solves for a verified execution plan that jointly optimizes **microbatch sizing, parallelism, recomputation, task ordering, and asynchronous collective communication and hierarchical data movement**.

![Workload and hardware shape training choices that trade compute, memory, and communication against one another.](docs/assets/resource-tradeoffs.svg)

Build, Measure, Plan and Execute work with both custom PyTorch models and catalog workloads. [Follow the pipeline in Python](docs/python/build-measure-plan-execute.md) or [use the training client](docs/python/client.md) to have LocalMotion coordinate the phases and manage workers.

## Models

For a custom PyTorch model, `localmotion.build_step` accepts your module, optimizer, loss and example inputs directly. You can also register the model in an extension package to train it through the client. See the [phase APIs](docs/python/phases.md) and [extension guide](docs/python/advanced/writing-extensions.md).

Built-in support (full-parameter and LoRA) via the [model catalog](docs/python/catalog.md):

- **Llama 3**
- **Qwen3** / **Qwen3-MoE**
- **Qwen3.5** / **Qwen3.5-MoE**
- **OLMoE**
- **GLM-5.3** / **GLM-5.3-Flash**
- **Inkling-2-Mini**

## Example workloads

| Workload | Tokens / step | Max sequence | GPU / Spill (per worker) | Example |
| --- | ---: | ---: | ---: | --- |
| `Qwen3.5-9B` (Full SFT) | 64K | 8K | 24 / 128 GiB | [qwen35_9b_full.py](examples/demos/qwen35_9b_full.py) |
| `Qwen3.5-35B-A3B` (LoRA SFT) | 64K | 8K | 24 / 128 GiB | [qwen35_35b_lora.py](examples/demos/qwen35_35b_lora.py) |
| `Qwen3.5-35B-A3B` (Long-context LoRA) | 128K | 128K | 31 / 128 GiB | [qwen35_35b_128k.py](examples/demos/qwen35_35b_128k.py) |
| `Qwen3-30B-A3B` (8-GPU DP pretraining) | 2M | 4K | 20 / 96 GiB | [qwen3_30b_dp8.py](examples/demos/qwen3_30b_dp8.py) |
| `GLM-5.3-Flash` (8-GPU DP LoRA SFT) | 256K | 32K | 77 / 96 GiB | [Post-training phase scripts](examples/posttrain/glm53-flash-lora-dp8/README.md) |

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
| [Client guide](docs/python/client.md) | Connections, training runs, plans, validation, and checkpoints |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable examples](examples/README.md) | Pretraining and post-training phase scripts, client demos, advanced workflows, and a custom extension |
| [Model catalog](docs/python/catalog.md) | Built-in models (Llama, Qwen3/3.5, OLMoE, GLM, Inkling), LoRA, and objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
