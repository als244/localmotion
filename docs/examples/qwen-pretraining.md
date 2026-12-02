# Walkthrough: Qwen3-30B-A3B pretraining on eight GPUs

Pretrain Qwen3-30B-A3B on FineWeb-Edu with eight-way data parallelism.
Compare four microbatch sizes under a 20 GiB GPU memory budget per worker.
Run the example modules from the repository root.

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

## Workload

`TrainingSetup` describes a model, objective, optimizer and global batch
limits. Build takes candidate microbatch sizes and parallelism layouts.
Plan takes memory budgets.

```python
from localmotion_client import (
    BatchConfig, Model, Objective, Optimizer, TrainingSetup, Weights,
)

workload = TrainingSetup(
    model=Model("qwen3moe", config={"preset": "30b-a3b"}, initialize=Weights.random(seed=0)),
    objective=Objective.sum(
        {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")},
        weights={"balance": 0.001},
    ),
    optimizer=Optimizer("adamw", precision={
        "gradient_dtype": "float32", "opt_state_dtype": "float32", "master_dtype": "float32",
    }),
    global_batch=BatchConfig(limits={
        "token_capacity": 2097152, "max_sequence_length": 4096, "max_sequences": 4096,
    }),
)
```

| Setting | Value |
| --- | --- |
| Model | `Qwen3-30B-A3B`, random initialization |
| Parallelism | 8-way DP (parameters ≥ 2 MiB sharded across workers; smaller ones replicated) |
| Global batch limits | Up to 2,097,152 tokens and 4,096 sequences per update, with at most 4,096 target positions per sequence |
| Precision | BF16 parameters; FP32 gradients, master weights, and Adam state |
| Memory budgets | 20 GiB device / 96 GiB spill per worker (768 GiB total spill) |

The objective combines token cross-entropy with an MoE load-balancing loss.
[Objective settings](../python/catalog.md#objectives)

## Build

On one GPU, capture each candidate microbatch size once for equivalent ranks.
`build.lm` contains Programs for all eight ranks. Build and Profile use
matching workload sources, LocalMotion sources, compute capability and toolchain.
Run `python -m examples.pretrain.qwen30b.build`. [Build script](../../examples/pretrain/qwen30b/build.py)

```python
from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

build_training(
    "build.lm", workload,
    build_candidates=BuildCandidates(
        microbatch_sizes=[8192, 16384, 32768, 65536],
        parallelism=[data_parallel(8)],
    ),
)
```

## Profile

`profile_training` uploads `build.lm` to a service on eight GPUs. Once task
and transfer measurements finish, the client downloads `profile.lm` and returns its path.
Run `python -m examples.pretrain.qwen30b.profile`. [Profiling script](../../examples/pretrain/qwen30b/profile.py)

```python
from examples.pretrain.qwen30b.service import local_client

with local_client() as service:
    profile = service.profile_training("build.lm", "profile.lm", progress=True).result()
```

## Plan

Eight CPU workers compare schedules using saved measurements. Each rank must
fit within 20 GiB of GPU memory and 96 GiB of spill. Open `plans.html` to see
which microbatch size won and inspect its predicted timeline. You can replan on
a compatible LocalMotion revision with the Qwen workload package installed.
Run `python -m examples.pretrain.qwen30b.plan`. [Planning script](../../examples/pretrain/qwen30b/plan.py)

```python
from localmotion import plan_training
from localmotion_client import Memory, PlanCandidates

plan_training(
    "profile.lm",
    "plans.lm",
    plan_candidates=PlanCandidates(memory=[Memory(device_gib=20, spill_gib=96)]),
    report="plans.html",
    workers=8,
)
```

## Execute

Run `python -m examples.pretrain.qwen30b.execute` for ten updates on eight GPUs.
LocalMotion packs variable-length documents into microbatches by default.
Here, `force_sequence_length=4096` mimics prepacked pretraining data. Each
global batch contains 512 contiguous windows of 4096 target tokens.

While an update runs, prepare the next batch. A live table tracks loss and
throughput. Learning rate warms up to `1e-5` over two steps and decays to
`1e-6`. The final update saves `traces/runtime.html`.
[Execution script](../../examples/pretrain/qwen30b/execute.py) · [Data and batching](../python/data.md)

```python
from examples.pretrain.qwen30b.execute import train
from examples.pretrain.qwen30b.service import local_client
from examples.data.text import DocumentBatches

with local_client() as service:
    training = service.create_training_client(plans="plans.lm").result()
    batches = DocumentBatches(
        "data/fineweb-qwen3", training=training, force_sequence_length=4096
    )
    train(training, batches, steps=10)
    training.close().result()
```

To let a training client coordinate this pipeline and submit batches, run the
[Qwen DP8 client demo](../../examples/demos/qwen3_30b_dp8.py). It also supports a
standalone build with `python -m examples.demos.qwen3_30b_dp8 --build-only build.lm`.
