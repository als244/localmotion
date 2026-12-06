<p align="center">
  <img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="440">
</p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a>
</p>

# LocalMotion

**High-throughput large model, long-context training under strict memory budgets.**

LocalMotion compiles PyTorch training steps, measures compute, memory, and communication costs, and solves for a verified execution plan that jointly optimizes **microbatch sizing, parallelism, recomputation, task ordering, and asynchronous collective communication and hierarchical data movement**.

## Build, measure, plan, execute

The same four phases apply to your own PyTorch model and to models in the catalog. This Qwen3-30B-A3B example builds on one GPU, measures on eight, plans on CPU and executes on eight. [Qwen pretraining walkthrough](docs/examples/qwen-pretraining.md)

For measurement and execution, `ServiceClient` sends work to a background `Server` that manages the GPU workers. Start it locally with `python serve.py &`. On Slurm, the service can run on the head node or on the first allocated compute node, with one `NodeDaemon` per GPU node. The snippets use the local endpoint. [Local startup](docs/python/client.md#start-the-service) · [Slurm startup](docs/python/advanced/deployment.md#multi-node-slurm-recipe)

### 1. Build

Define the Qwen workload, then choose the layouts and microbatch shapes to compile. This build saves programs for eight data-parallel ranks at 8K, 16K, 32K and 64K tokens per rank in `builds.lm`. [Build script](examples/pretrain/qwen30b/build.py)

```python
from localmotion import build_training
from localmotion_client import (
    BuildCandidates,
    Model,
    Objective,
    Optimizer,
    TrainingSetup,
    Weights,
)
from localmotion_client.parallelism import data_parallel

workload = TrainingSetup(
    model=Model(
        "qwen3moe",
        config={"preset": "30b-a3b"},
        initialize=Weights.random(seed=0),
    ),
    objective=Objective.sum(
        {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")},
        weights={"balance": 0.001},
    ),
    optimizer=Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "float32",
            "opt_state_dtype": "float32",
            "master_dtype": "float32",
        },
    ),
)

# Each size is a token capacity for one microbatch on each input partition.
build_training(
    "builds.lm",
    workload,
    build_candidates=BuildCandidates(
        parallelism=[data_parallel(8)],
        microbatch_sizes=[8192, 16384, 32768, 65536],
        microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
    ),
)
```

### 2. Measure

The client uploads `builds.lm` to the service, which measures task runtimes, memory and communication on the target GPUs. The client downloads `measurements.lm` automatically. The returned path is on the machine running this script. [Measurement script](examples/pretrain/qwen30b/measure.py)

```python
from localmotion_client import ServiceClient

with ServiceClient("http://127.0.0.1:8000") as service:
    service.measure_training("builds.lm", "measurements.lm").result()
```

### 3. Plan

On CPU, choose a global batch size and GPU and spill budgets. Changing the update size reuses the same `measurements.lm`. For a full update, compare 32 × 8K, 16 × 16K, 8 × 32K and 4 × 64K tokens per rank. `plans.lm` holds the admitted plans. `plans.html` shows their estimated runtimes and memory use. [Planning script](examples/pretrain/qwen30b/plan.py)

```python
from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

plan_training(
    "measurements.lm",
    "plans.lm",
    global_batch=BatchConfig(limits={"token_capacity": 2097152}),
    plan_candidates=PlanCandidates(memory=[Memory(device_gib=20, spill_gib=96)]),
    report="plans.html",
    workers=8,
)
```

### 4. Execute

LocalMotion supports variable-length sequences and packs each global batch into microbatches across the GPUs. This example reads FineWeb-Edu in contiguous 4096-token windows to match the layout of a pretraining dataset prepared with uniform sequence lengths.

Load `plans.lm` and train for ten updates. The live table shows loss and throughput, and the final update writes a runtime trace. [Data, batches and model inputs](docs/python/data.md) · [Execution script](examples/pretrain/qwen30b/execute.py)

```python
from examples.data.text import DocumentBatches
from localmotion_client import ServiceClient
from localmotion_client.display import CommandTable
from localmotion_client.schedules import WarmupCosine
from localmotion_client.text import text_batch_statistics

steps = 10
lr_sched = WarmupCosine(lr=1e-5, min_lr=1e-6, warmup_steps=2, total_steps=steps)
table = CommandTable()

with ServiceClient("http://127.0.0.1:8000") as service:
    training = service.create_training_client(plans="plans.lm").result()

    data = DocumentBatches(
        "data/fineweb-qwen3",
        training=training,
        force_sequence_length=4096,
    )
    batches = iter(data)

    def submit(step):
        batch = next(batches)
        pending_step = training.step(
            batch,
            optim={"lr": lr_sched(step)},
            runtime_trace=(step == steps - 1),
        )
        return table.track("step", pending_step, batch=text_batch_statistics(batch))

    pending_step = submit(0)
    for step in range(1, steps):
        # Upload and pack the next batch while the current update runs.
        next_step = submit(step)
        pending_step.result()
        pending_step = next_step

    result = pending_step.result()
    result.traces[0].download_report("traces/runtime.html").result()
    training.close().result()
```

To have LocalMotion coordinate these phases and manage training workers for you, use the [training client](docs/python/client.md).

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

Concrete configurations from the [runnable demos](examples/demos/README.md):

| Workload | Tokens / step | Max sequence | GPU / Spill (per worker) | Demo |
| --- | ---: | ---: | ---: | --- |
| `Qwen3.5-9B` (Full SFT) | 64K | 8K | 24 / 128 GiB | [qwen35_9b_full.py](examples/demos/qwen35_9b_full.py) |
| `Qwen3.5-35B-A3B` (LoRA SFT) | 64K | 8K | 24 / 128 GiB | [qwen35_35b_lora.py](examples/demos/qwen35_35b_lora.py) |
| `Qwen3.5-35B-A3B` (Long-context LoRA) | 128K | 128K | 31 / 128 GiB | [qwen35_35b_128k.py](examples/demos/qwen35_35b_128k.py) |
| `Qwen3-30B-A3B` (8-GPU DP pretraining) | 2M | 4K | 20 / 96 GiB | [qwen3_30b_dp8.py](examples/demos/qwen3_30b_dp8.py) |

## Install

On a **Linux compute node** with an NVIDIA driver and CUDA toolkit (`nvcc`):

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
./scripts/setup.sh
source .venv/bin/activate
```

The compute-node install includes the engine (`Server` and `NodeDaemon`), client, and offline planner. For a standalone **client-only** install (Linux/macOS, Python 3.12+ and NumPy only), an existing **Conda** environment, or the **CPU-only offline planner**, see the [installation guide](docs/install.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Documentation (Read the Docs)](https://localmotion.readthedocs.io/en/latest/) | Hosted user guides and Python API reference |
| [Installation](docs/install.md) | Compute-node, client-only, Conda, and CPU-only offline planner setup |
| [LocalMotion Pipeline](docs/python/phases.md) | Phase inputs, outputs and public APIs |
| [Client guide](docs/python/client.md) | Connections, training runs, plans, validation, and checkpoints |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable examples](examples/README.md) | Pretraining phase scripts, client demos, advanced workflows, and a custom extension |
| [Model catalog](docs/python/catalog.md) | Built-in models (Llama, Qwen3/3.5, OLMoE, GLM, Inkling), LoRA, and objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
