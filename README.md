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

The model catalog supports full-parameter and LoRA training for these families. [Catalog and presets](docs/python/catalog.md)

- **Inkling-2-Mini**
- **GLM-5.3** / **GLM-5.3-Flash**
- **Qwen3.5**, **Qwen3.6**, **Qwen3.8** (dense)
- **Qwen3.5-MoE**, **Qwen3.6-MoE**
- **Qwen3** / **Qwen3-MoE**
- **OLMoE**
- **Llama 3**

## Example workloads

Memory budgets are per GPU worker. Step duration comes from the linked rank-0 device trace. Throughput counts all input tokens in that update and is reported per GPU.

| Workload | Tokens /<br>step | Max seq.<br>len. | # GPUs | GPU<br>arch. | GPU budget<br>(GiB) | Host budget<br>(GiB) | Step duration<br>(s) | Throughput<br>(tok/s/GPU) | Plan<br>report | Runtime<br>report | Source |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Inkling-2-Mini<br>LoRA | 64K | 8K | 1 | Blackwell<br>RTX 5090 | 30 | 160 | 15.95 | 4,109 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/runtime.html) | [Code](examples/demos/inkling2_mini_lora.py) |
| GLM-5.3-Flash<br>LoRA SFT | 256K | 32K | 8 | Hopper<br>H100 | 77 | 96 | 11.78 | 2,781 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/runtime.html) | [Code](examples/posttrain/glm53-flash-lora-dp8/README.md) |
| Qwen3.6-27B<br>LoRA | 64K | 64K | 1 | Blackwell<br>RTX 5090 | 30 | 128 | 71.31 | 919 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/runtime.html) | [Code](examples/demos/qwen36_27b_64k.py) |
| Qwen3.5-9B<br>Full SFT | 65,201 | 8K | 1 | Blackwell<br>RTX 5090 | 24 | 128 | 17.95 | 3,632 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/runtime.html) | [Code](examples/demos/qwen35_9b_full.py) |
| Qwen3.5-35B-A3B<br>LoRA SFT | 65,201 | 8K | 1 | Blackwell<br>RTX 5090 | 24 | 128 | 10.84 | 6,017 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/runtime.html) | [Code](examples/demos/qwen35_35b_lora.py) |
| Qwen3.5-35B-A3B<br>LoRA | 32K | 32K | 1 | Blackwell<br>RTX 5090 | 12 | 128 | 8.34 | 3,927 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/runtime.html) | [Code](examples/demos/qwen35_35b_32k.py) |
| Qwen3.5-35B-A3B<br>LoRA | 128K | 128K | 1 | Blackwell<br>RTX 5090 | 31 | 128 | 52.38 | 2,502 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/runtime.html) | [Code](examples/demos/qwen35_35b_128k.py) |
| Qwen3.5-35B-A3B<br>LoRA SFT replay | 65,201 | 8K | 1 | Blackwell<br>RTX 5090 | 24 | 128 | 10.84 | 6,017 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-replay/runtime.html) | [Code](examples/demos/saved_plan.py) |
| Qwen3-30B-A3B<br>DP pretraining | 2M | 4K | 8 | Hopper<br>H100 | 20 | 96 | 18.90 | 13,871 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8/plans.html) | [Trace](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8/runtime.html) | [Code](examples/pretrain/qwen30b) |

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
| [Model catalog](docs/python/catalog.md) | Supported architectures and checkpoints, LoRA, and training objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
