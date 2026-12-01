<p align="center">
  <img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="440">
</p>

<p align="center">
  <a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a>
</p>

# LocalMotion

**High-throughput model training under strict, tight memory budgets.**

LocalMotion compiles PyTorch training steps, profiles their actual compute and memory costs on hardware, and solves for a verified execution plan that jointly optimizes **microbatch sizing, task ordering, recomputation, parallelism, collective communication, and asynchronous GPU ↔ spill data movement**.

- **Certified memory budgets:** The planner verifies that scheduled allocations fit the configured device and spill pools before training starts.
- **Inspect before you train:** Download an offline interactive `plans.html` showing predicted step time, compute/transfer lanes, and GPU/spill occupancy, then compare against measured `traces/runtime.html` traces.
- **Decoupled service architecture:** A lightweight NumPy-only client (`ServiceClient`) submits global batches to a coordinating `Server` endpoint—locally, over SSH, or over HTTPS. On one machine the service drives local GPUs directly; across multiple (even heterogeneous) machines, a `NodeDaemon` on each compute node registers outbound with the service while workers run direct GPU collectives. Datasets always stay on the client.

## Models

Built-in support (full-parameter and LoRA) via the [model catalog](docs/python/catalog.md):

- **Llama 3**
- **Qwen3** / **Qwen3-MoE**
- **Qwen3.5** / **Qwen3.5-MoE**
- **OLMoE**
- **GLM-5.3** / **GLM-5.3-Flash**
- **Inkling-2-Mini**

You can also train **your own custom PyTorch models**: register them in an [extension package](docs/python/advanced/writing-extensions.md) to use the client/server service, or call `import localmotion` directly through the [phase API](docs/python/phases.md).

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

## Start the service

Set `LOCALMOTION_TOKEN` to a shared secret (32–512 ASCII characters) on both service and client:

```bash
export LOCALMOTION_TOKEN="$(openssl rand -hex 24)"
```

For single-node training, save this as `serve.py` on the compute node and run `python serve.py`:

```python
from localmotion.server import Server

Server(service_root="runs/service", model_root="/path/to/models").serve()
```

The service listens on `127.0.0.1:8000` and uses its local GPUs directly (`service_root` stores sessions, logs, reports, and checkpoints; omit `model_root` if you do not have local pretrained checkpoint directories). To coordinate **multiple machines** (including heterogeneous GPUs), start the service with `Allocation.controller()` and run a `NodeDaemon` on each compute node—clients connect to the same service endpoint with the same API. See [Service deployment](docs/python/advanced/deployment.md#multi-node-deployment-with-node-daemons).

## Quickstart: Fine-tune Qwen3.5-9B

First [prepare UltraChat](docs/examples/client-training.md#prepare-ultrachat) (shared by both Qwen3.5 fine-tuning examples). Then run from the repository root with the same `LOCALMOTION_TOKEN`:

```python
from pathlib import Path

from examples.training.text_data import ConversationBatches
from localmotion_client import (
    BatchConfig, Memory, Model, Objective, Optimizer, ServiceClient,
)

data = ConversationBatches(
    "data/ultrachat-qwen35", max_sequence_length=8192, tokens_per_step=65536,
)
model = Model.from_pretrained("Qwen/Qwen3.5-9B")
optimizer = Optimizer("adamw", precision={
    "gradient_dtype": "bfloat16", "opt_state_dtype": "bfloat16", "master_dtype": "bfloat16",
    "parameter_rounding": "stochastic", "opt_state_rounding": "stochastic",
})

service = ServiceClient("http://127.0.0.1:8000")
training = service.create_training_client(
    model=model,
    objective=Objective("cross_entropy"),
    optimizer=optimizer,
    batch=BatchConfig(limits={
        "token_capacity": 65536, "max_sequence_length": 8192, "max_sequences": 64,
    }),
    memory=Memory(device_gib=24, spill_gib=128),
    progress=True,
).result()

# Inspect the predicted schedule and memory breakdown offline before training.
training.plans.report().result().download("plans.html").result()

for step, batch in enumerate(data):
    result = training.step(
        batch, optim={"lr": 1e-5}, runtime_trace=(step == 9),
    ).result()
    print(result.completed_updates, result.loss)
    if step == 9:
        Path("traces").mkdir(exist_ok=True)
        result.traces[0].download_report("traces/runtime.html").result()
        break

training.save_checkpoint(name="latest").result()
training.close().result()
service.close()
```

- **Remote client over SSH:** On another Linux or macOS machine, install `./packages/client`, set the same `LOCALMOTION_TOKEN`, import `SSH` from `localmotion_client`, and replace `ServiceClient("http://127.0.0.1:8000")` with `ServiceClient(ssh=SSH("training-host", 8000))`.
- **Memory budgets:** `Memory(device_gib=24, spill_gib=128)` sets per-worker execution and spill budgets; leave headroom on the host for runtime overhead and batch staging.
- **Reports:** Open `plans.html` and `traces/runtime.html` locally in any browser (both work offline). To overlap client batch submission with GPU execution, queue the next `training.step(...)` before calling `.result()` on the previous one (see [qwen35_9b_full.py](examples/demos/qwen35_9b_full.py)).

## More workflows

- **LoRA fine-tuning (`Qwen3.5-35B-A3B`):** Replace the `model` definition above:
  ```python
  from localmotion_client import LoRA, Model

  model = Model.from_pretrained("Qwen/Qwen3.5-35B-A3B", lora=LoRA(rank=32, alpha=32))
  ```
- **Multi-GPU pretraining (`Qwen3-30B-A3B` on 8 GPUs):** Start `serve.py` once inside an 8-GPU host allocation and pass `parallelism=data_parallel(8)`. See the [8-GPU pretraining guide](docs/examples/client-training.md#eight-gpu-data-parallel-pretraining) and [qwen3_30b_dp8.py](examples/demos/qwen3_30b_dp8.py).
- **Direct engine API (`import localmotion`):** Build, profile, plan, and execute custom PyTorch models directly without the service — see the [phase guide](docs/python/phases.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Documentation (Read the Docs)](https://localmotion.readthedocs.io/en/latest/) | Hosted user guides and Python API reference |
| [Installation](docs/install.md) | Compute-node, client-only, Conda, and CPU-only offline planner setup |
| [Client guide](docs/python/client.md) | Connections, training runs, plans, validation, and checkpoints |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable demos](examples/demos/README.md) | Ready-to-run fine-tuning, long-context, saved-plan, and offline-sweep scripts |
| [Model catalog](docs/python/catalog.md) | Built-in models (Llama, Qwen3/3.5, OLMoE, GLM, Inkling), LoRA, and objectives |
| [Advanced usage](docs/python/advanced/README.md) | Preparation tuning, split updates, custom extensions, and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
