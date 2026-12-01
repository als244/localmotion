# Qwen3-30B-A3B pretraining on eight GPUs

Build on one GPU, profile on eight, plan on CPU and execute on eight. Run the
modules below from the repository root, using a working directory shared by
the jobs or copying the named artifacts between them.

## Prepare FineWeb-Edu

Execution reads FineWeb-Edu tokenized with the Qwen3-30B-A3B tokenizer.

```bash
python -m tools.datasets.prepare_text \
    --tokenizer Qwen/Qwen3-30B-A3B \
    --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/{:03d}_00000.parquet' \
    --max-train-tokens 100000000 \
    --out data/fineweb-qwen3
```

## Define the workload

The workload defines the model, objective, optimizer, global batch limits and parallelism. Pass the microbatch sizes to Build and the execution memory budgets to Plan.

```python
from localmotion_client import (
    BatchConfig, Model, Objective, Optimizer, TrainingSetup, Weights,
)
from localmotion_client.parallelism import data_parallel

workload = TrainingSetup(
    model=Model("qwen3moe", config={"preset": "30b-a3b"}, initialize=Weights.random(seed=0)),
    objective=Objective.sum(
        {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")},
        weights={"balance": 0.001},
    ),
    optimizer=Optimizer("adamw", precision={
        "gradient_dtype": "float32", "opt_state_dtype": "float32", "master_dtype": "float32",
        "parameter_rounding": "stochastic",
    }),
    parallelism=data_parallel(8),
    global_batch=BatchConfig(limits={
        "token_capacity": 2097152, "max_sequence_length": 4096, "max_sequences": 4096,
    }),
)
```

| Setting | Value |
| --- | --- |
| Model | `Qwen3-30B-A3B`, random initialization |
| Parallelism | 8-way DP (parameters ≥ 2 MiB sharded across workers; smaller ones replicated) |
| Global batch | 512 × 4,096 = 2,097,152 tokens (16 × 16K, 8 × 32K or 4 × 64K tokens per rank) |
| Precision | BF16 parameters; FP32 gradients, master weights, and Adam state |
| Memory budgets | 20 GiB device / 96 GiB spill per worker (768 GiB total spill) |

The [objective settings](../python/catalog.md#objectives) explain the MoE load-balancing loss.

## Run the four phases

**1. Build on one GPU.** The builder captures equivalent ranks once and writes
all eight logical ranks' Programs to `build.lm`. The build GPU can be a
different model from the training GPUs if its compute capability and toolchain
match. Use the same workload and LocalMotion sources for build and profiling.
Run `python -m examples.pretrain.qwen30b.build`. [Build script](../../examples/pretrain/qwen30b/build.py)

```python
from localmotion import build_training
from localmotion_client import BuildCandidates

build_training(
    "build.lm", workload,
    build_candidates=BuildCandidates(microbatch_sizes=[16384, 32768, 65536]),
)
```

**2. Profile on eight GPUs.** The client uploads `build.lm` to the service.
The service measures its tasks and transfers. The client automatically downloads
`profile.lm` and returns its local path when profiling finishes.
Run `python -m examples.pretrain.qwen30b.profile`. [Profiling script](../../examples/pretrain/qwen30b/profile.py)

```python
from examples.pretrain.qwen30b.service import local_client

with local_client() as service:
    profile = service.profile_training("build.lm", "profile.lm", progress=True).result()
```

**3. Plan on CPU.** The planner uses the saved measurements to select the
schedule and verify each rank's memory layout. Open `plans.html` to inspect the
predicted step. A compatible LocalMotion or workload revision can replan the
same measurements. The planner needs the workload package that supplied the
model. Run `python -m examples.pretrain.qwen30b.plan`. [Planning script](../../examples/pretrain/qwen30b/plan.py)

```python
from localmotion import plan_training
from localmotion_client import Memory

plan_training(
    "profile.lm", "plans.lm", memory=Memory(device_gib=20, spill_gib=96),
    report="plans.html", workers=8,
)
```

**4. Execute on eight GPUs.** The execution script starts a fresh service on
matching hardware and uploads `plans.lm`. It runs one FineWeb-Edu update,
prints its loss and saves the first rank's timeline as `traces/runtime.html`.
Run `python -m examples.pretrain.qwen30b.execute`. [Execution script](../../examples/pretrain/qwen30b/execute.py)

```python
from examples.pretrain.qwen30b.service import local_client
from examples.training.text_data import TokenBatches

data = TokenBatches("data/fineweb-qwen3", sequence_length=4096, sequences_per_step=512)
with local_client() as service:
    saved = service.artifacts.upload("plans.lm").result()
    training = service.create_training_client(plans=saved).result()
    result = training.step(data[0], optim={"lr": 1e-5}, runtime_trace=True).result()
    print(result.completed_updates, result.loss)
    result.traces[0].download_report("traces/runtime.html").result()
    training.close().result()
```

For a single eight-GPU allocation, the runnable client demo coordinates the
four phases and submits batches. It also supports a standalone build with
`python -m examples.demos.qwen3_30b_dp8 --build-only build.lm`. See
[qwen3_30b_dp8.py](../../examples/demos/qwen3_30b_dp8.py).
