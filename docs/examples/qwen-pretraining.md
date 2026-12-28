# Walkthrough: Qwen3-30B-A3B pretraining on eight GPUs

Pretrain Qwen3-30B-A3B on FineWeb-Edu with eight-way data parallelism.
Compare four microbatch sizes under a 24 GiB GPU memory budget per worker.
Run the example modules from the repository root. They write to `runs/qwen30b/`
by default. Snippets below use filenames relative to that output directory.
Start a service for Measure and Execute and set `LOCALMOTION_TOKEN`. [Service setup](../python/client.md#start-the-service)

## Prepare FineWeb-Edu

Execution reads FineWeb-Edu tokenized with the Qwen3-30B-A3B tokenizer.
For the 51-update benchmark, prepare at least 106,954,753 training tokens
to supply 51 full batches and the final next-token target.

```bash
python -m tools.datasets.prepare_text \
    --tokenizer Qwen/Qwen3-30B-A3B \
    --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/{:03d}_00000.parquet' \
    --max-train-tokens 112000000 \
    --out data/fineweb-qwen3
```

## Workload

`TrainingSetup` describes the model, objective and optimizer. Build takes physical microbatch limits and parallelism layouts. Plan sets the global batch and memory budgets.

```python
from localmotion_client import (
    Model, Objective, Optimizer, TrainingSetup, Weights,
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
)
```

| Setting | Value |
| --- | --- |
| Model | `Qwen3-30B-A3B`, random initialization |
| Parallelism | 8-way DP (parameters ≥ 2 MiB sharded across workers; smaller ones replicated) |
| Microbatch limits at Build | Up to 128 sequences per input partition, each at most 4096 tokens |
| Global batch limits at Plan | 2,097,152 tokens across eight input partitions, or 512 full 4096-token windows |
| Precision | BF16 parameters; FP32 gradients, master weights, and Adam state |
| Memory budgets | 24 GiB device / 96 GiB spill per worker (768 GiB total spill) |

The objective combines token cross-entropy with an MoE load-balancing loss.
[Objective settings](../python/catalog.md#objectives)

## Build

On one GPU, capture each candidate microbatch size once for equivalent ranks.
`builds.lm` contains Programs for all eight ranks. Build and Measure use
matching workload sources, LocalMotion sources, compute capability and toolchain.
Run `python -m examples.pipeline.qwen30b.build`. [Build script](../../examples/pipeline/qwen30b/build.py)

```python
from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

build_training(
    "builds.lm", workload,
    build_candidates=BuildCandidates(
        microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
        microbatch_sizes=[8192, 16384, 32768, 65536],
        parallelism=[data_parallel(8)],
    ),
)
```

## Measure

`measure_training` uploads `builds.lm` to a service on eight GPUs. Once task
and transfer measurements finish, the client downloads `measurements.lm` and returns its path.
Run `python -m examples.pipeline.qwen30b.measure`. [Measurement script](../../examples/pipeline/qwen30b/measure.py)

```python
from localmotion_client import ServiceClient

with ServiceClient("http://127.0.0.1:8000") as service:
    service.measure_training("builds.lm", "measurements.lm", progress=True).result()
```

## Plan

Eight CPU workers compare schedules using saved measurements. By default, each
rank has a budget of 24 GiB of GPU memory and 96 GiB of spill. Open `plans.html` to see
which microbatch size won and inspect its predicted timeline. To plan for 1,048,576 tokens per update, change `token_capacity` and rerun only this phase. You can replan on
a compatible LocalMotion revision with the Qwen workload package installed.
Run `python -m examples.pipeline.qwen30b.plan`. [Planning script](../../examples/pipeline/qwen30b/plan.py)

To try a different GPU budget, reuse `measurements.lm` and run
`python -m examples.pipeline.qwen30b.plan --device-gib 20`. If you built with
`--layout compare-8`, Plan considers both DP8 and EP8 at the new budget.
Use a separate output directory for each budget to keep the reports together.

```python
from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

plan_training(
    "measurements.lm",
    "plans.lm",
    global_batch=BatchConfig(limits={"token_capacity": 2097152}),
    plan_candidates=PlanCandidates(memory=[Memory(device_gib=24, spill_gib=96)]),
    report="plans.html",
    workers=8,
)
```

## Execute

Run `python -m examples.pipeline.qwen30b.execute` for ten updates on eight GPUs.
LocalMotion packs variable-length documents into microbatches by default.
Here, `force_sequence_length=4096` mimics prepacked pretraining data. Each
global batch contains 512 contiguous windows of 4096 target tokens.

Submit the next batch before waiting for the current update. This lets upload
and packing overlap GPU execution. A live table tracks loss and
throughput. Learning rate warms up to `1e-5` over two steps and decays to
`1e-6`. The final update saves `runtime.html` in the run directory.
[Execution script](../../examples/pipeline/qwen30b/execute.py) · [Data and batching](../python/data.md)

```python
from examples.pipeline.qwen30b.execute import train
from localmotion_client import ServiceClient
from examples.data.text import DocumentBatches

with ServiceClient("http://127.0.0.1:8000") as service:
    training = service.create_training_client(plans="plans.lm").result()
    batches = DocumentBatches(
        "data/fineweb-qwen3", training=training, force_sequence_length=4096
    )
    train(training, batches, steps=10, report="runtime.html")
    training.close().result()
```

The Qwen DP8 demo shows how to have the training client coordinate this pipeline.
[Python training script](../../examples/client/qwen3_30b_dp8.py)

The same scripts can also compare DP8 with EP8 or flat DP16 with two eight-rank
replicas. See the [benchmark configurations](../../examples/pipeline/qwen30b/README.md#eight-gpus)
and [distributed H100 results](../benchmarks.md#distributed-h100) for memory sweeps,
plans and runtime traces.
