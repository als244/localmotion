<p align="center">
  <img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="440">
</p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a>
</p>

# LocalMotion

**Powers high-throughput large model, long-context training under strict memory budgets**

![Workload and hardware shape training choices that trade compute, memory, and communication against one another.](docs/assets/resource-tradeoffs.svg)

LocalMotion compiles PyTorch training steps, measures compute, memory, and communication costs, and solves for a verified execution plan that jointly optimizes **microbatch sizing, parallelism, recomputation, task ordering, and asynchronous collective communication and hierarchical data movement**.

Build, Measure, Plan and Execute work with both custom PyTorch models and catalog workloads. [Follow the pipeline in Python](docs/python/build-measure-plan-execute.md) or [use the training client](docs/python/client.md) to have LocalMotion coordinate the phases and manage workers.

## Models

For a custom PyTorch model, `localmotion.build_step` accepts your module, optimizer, loss and example inputs directly. You can also register the model in an extension package to train it through the client. See the [phase APIs](docs/python/phases.md) and [extension guide](docs/python/advanced/writing-extensions.md).

### Built-in models

LocalMotion supports full-parameter, partial-parameter, and LoRA training. The model links below are representative checkpoints for text training. [Architecture names and presets](docs/python/catalog.md#model-architectures)

| Family | Models |
| --- | --- |
| Inkling | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| GLM | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)<br>[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| Qwen | **Qwen4** [35B-A3B](packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md)<br>**Qwen3.8** [27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)<br>**Qwen3.6** [27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)<br>**Qwen3.5** [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [27B](https://huggingface.co/Qwen/Qwen3.5-27B)<br>**Qwen3.5 MoE** [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) · [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) · [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)<br>**Qwen3** [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [4B](https://huggingface.co/Qwen/Qwen3-4B) · [8B](https://huggingface.co/Qwen/Qwen3-8B) · [14B](https://huggingface.co/Qwen/Qwen3-14B) · [32B](https://huggingface.co/Qwen/Qwen3-32B)<br>**Qwen3 MoE** [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) |
| OLMoE | [OLMoE-1B-7B-0125](https://huggingface.co/allenai/OLMoE-1B-7B-0125) |
| Llama 3 | **Llama 3.2** [1B](https://huggingface.co/meta-llama/Llama-3.2-1B) · [3B](https://huggingface.co/meta-llama/Llama-3.2-3B)<br>**Llama 3.1** [8B](https://huggingface.co/meta-llama/Llama-3.1-8B) · [70B](https://huggingface.co/meta-llama/Llama-3.1-70B) · [405B](https://huggingface.co/meta-llama/Llama-3.1-405B) |

## Benchmarked workloads

[Distributed H100](#distributed-h100) · [Single H100](#single-h100) · [Single RTX 5090](#single-rtx-5090)

Model names link to runnable examples. Sequence length and global batch are in tokens.
**GPU / spill** lists the GPU and host spill budgets per rank in GiB. Allow extra host RAM for staging, tracing and the file cache.

Throughput uses the update in each **Runtime** report, dividing global tokens by elapsed seconds and GPU count.
All LoRA runs use rank 32, alpha 32 and the [default targets for each model family](docs/python/advanced/build/moe-lora.md).

**Memory** shows offline Plan estimates of step time, tok/s/GPU, effective compute, idle and recompute as the device budget changes.
Effective compute is 100% minus idle and confirmed recompute.
The planner reconsiders the original candidates at each budget, keeping the workload, GPU count, spill budget and transfer rates fixed.

### Distributed H100

| Model | Training | GPUs | Seq. length | Global batch | GPU / spill | tok/s/GPU | Reports |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Qwen3-30B-A3B](examples/pipeline/qwen30b/README.md#sixteen-gpus) | Pretraining (DP16) | 16 | 4K | 2M | 20 / 96 | 14,579 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/memory.html) |
| [Qwen3-30B-A3B](examples/pipeline/qwen30b/README.md#eight-gpus) | Pretraining (EP8) | 8 | 4K | 2M | 10 / 96 | 9,729 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/memory.html) |
| [Qwen3-30B-A3B](examples/pipeline/qwen30b/README.md#eight-gpus) | Pretraining (DP8) | 8 | 4K | 2M | 20 / 96 | 14,784 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/memory.html) |
| [Qwen3-30B-A3B](examples/pipeline/qwen30b/README.md#eight-gpus) | Pretraining (DP8) | 8 | 4K | 2M | 24 / 96 | 15,545 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/memory.html) |
| [GLM-5.3-Flash](examples/pipeline/glm53_flash/README.md) | LoRA | 8 | 32K | 256K | 50 / 96 | 2,916 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/memory.html) |

### Single H100

| Model | Training | Seq. length | Global batch | GPU / spill | tok/s/GPU | Reports |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Qwen4-35B-A3B](examples/pipeline/qwen4/README.md#256k-lora) | LoRA | 256K | 256K | 75 / 256 | 9,472 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/memory.html) |
| [Qwen4-35B-A3B](examples/pipeline/qwen4/README.md#h100-benchmark) | Last two blocks | 128K | 128K | 24 / 112 | 24,045 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/memory.html) |

### Single RTX 5090

| Model | Training | Seq. length | Global batch | GPU / spill | tok/s/GPU | Reports |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Qwen3.5-9B](examples/client/qwen35_9b_full.py) | Full Finetune | 8K | 64K | 24 / 128 | 3,642 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/memory.html) |
| [Inkling-2-Mini](examples/client/inkling2_mini_8gib.py) | LoRA | 8K | 64K | 8 / 64 | 3,888 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora-8gib/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora-8gib/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora-8gib/memory.html) |
| [Inkling-2-Mini](examples/client/inkling2_mini_lora.py) | LoRA | 8K | 64K | 30 / 64 | 4,357 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/memory.html) |
| [Inkling-2-Mini](examples/client/inkling2_mini_64k.py) | LoRA | 64K | 64K | 30 / 64 | 2,869 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/memory.html) |
| [Qwen4-35B-A3B](examples/pipeline/qwen4/README.md#64k-lora) | LoRA | 64K | 64K | 24 / 112 | 4,704 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/memory.html) |
| [Qwen4-35B-A3B](examples/pipeline/qwen4/README.md#64k-last-two-blocks) | Last two blocks | 64K | 64K | 24 / 112 | 12,164 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/memory.html) |
| [Qwen4-35B-A3B](examples/pipeline/qwen4/README.md#128k-last-two-blocks) | Last two blocks | 128K | 128K | 24 / 112 | 12,197 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/memory.html) |
| [Qwen3.6-27B](examples/client/qwen36_27b_64k.py) | LoRA | 64K | 64K | 30 / 128 | 957 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/memory.html) |
| [Qwen3.5-35B-A3B](examples/client/qwen35_35b_lora.py) | LoRA | 8K | 64K | 24 / 128 | 6,889 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/memory.html) |
| [Qwen3.5-35B-A3B](examples/client/qwen35_35b_32k.py) | LoRA | 32K | 32K | 12 / 128 | 4,427 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/memory.html) |
| [Qwen3.5-35B-A3B](examples/client/qwen35_35b_128k.py) | LoRA | 128K | 128K | 31 / 128 | 2,698 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/memory.html) |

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
| [Client guide](docs/python/client.md) | [Start a training service](docs/python/client.md#start-the-service), submit updates, validate batches and save checkpoints |
| [Qwen4 multimodal training](docs/examples/qwen4-multimodal.md) | Train LoRA on local images, video and text in an 8K decoder microbatch |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable examples](examples/README.md) | Qwen and GLM pipeline scripts, training client recipes, advanced workflows, and a custom extension |
| [Model catalog](docs/python/catalog.md) | Supported architectures and checkpoints, LoRA, and training objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
