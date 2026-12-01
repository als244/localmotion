# Prepare data and run training examples

The [Quickstart](../../README.md) and [demo collection](../../examples/demos/README.md) train on real text corpora using each model's own tokenizer. Prepare the tokenized files once on a machine with Hugging Face access, then keep them on the client—training itself needs only NumPy and `localmotion-client`.

## Prepare UltraChat

Shared by the `Qwen3.5-9B` (full-parameter) and `Qwen3.5-35B-A3B` (LoRA) fine-tuning examples. Run from the repository root in the server's training environment:

```bash
python -m tools.datasets.prepare_chat \
    --tokenizer Qwen/Qwen3.5-9B \
    --dataset HuggingFaceH4/ultrachat_200k \
    --files data/train_sft-00000-of-00003-a3ecf92756993583.parquet \
    --max-train-tokens 100000000 \
    --out data/ultrachat-qwen35
```

Pass a local checkpoint directory to `--tokenizer` if you already have the weights on disk. This renders conversations with the model's chat template, writes token files and assistant-only loss masks, and holds out the first million tokens for validation. Increase `--max-train-tokens` to include more of this shard.

If running the client on a separate machine, copy the directory over:

```bash
mkdir -p data
rsync -a training-host:/path/to/localmotion/data/ultrachat-qwen35 data/
```

How `ConversationBatches` behaves:
- Reads complete, variable-length conversations via memory maps (never splits or merges conversations; skips any above `max_sequence_length` or without assistant targets).
- Packs conversations up to `tokens_per_step` and `max_sequences`; each conversation keeps its own attention boundary.
- Averages cross-entropy loss across all assistant target tokens in the global batch (prompts and padding are excluded from the denominator).

## Fine-tune Inkling-2-Mini on text

Prepare FineWeb-Edu with the Inkling tokenizer (eight 8,192-token windows per 65,536-token update):

```bash
python -m tools.datasets.prepare_text \
    --tokenizer thinkingmachines/Inkling-2-Mini \
    --dataset HuggingFaceFW/fineweb-edu --files sample/10BT/000_00000.parquet \
    --val-tokens 0 --max-train-tokens 1200000 --out data/fineweb-inkling
```

With the service running and `LOCALMOTION_TOKEN` set, run the demo locally (`--url http://127.0.0.1:8000`) or remotely (`--host training-host`):

```bash
python -m examples.demos.inkling2_mini_lora --url http://127.0.0.1:8000
```

Pass `--checkpoint /absolute/server/path/to/Inkling-2-Mini` to load weights already on the server. The demo trains rank-32 LoRA within 30 GiB device / 160 GiB spill across 8K, 16K, and 32K microbatch candidates and downloads `plans.html` and `traces/runtime.html`. See [inkling2_mini_lora.py](../../examples/demos/inkling2_mini_lora.py).

## Prepare FineWeb-Edu for Qwen3.5

Used by the long-context demos and the [Qwen3.5 LoRA CLI app](../../examples/training/README.md):

```bash
python -m tools.datasets.prepare_text \
    --tokenizer Qwen/Qwen3.5-35B-A3B \
    --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/{:03d}_00000.parquet' \
    --max-train-tokens 100000000 \
    --out data/fineweb-qwen35
```

The first 5M tokens go to `val.bin` (`--val-tokens` overrides this).

## Eight-GPU data-parallel pretraining

Prepare FineWeb-Edu with the **Qwen3** tokenizer (not interchangeable with Qwen3.5):

```bash
python -m tools.datasets.prepare_text \
    --tokenizer Qwen/Qwen3-30B-A3B \
    --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/{:03d}_00000.parquet' \
    --max-train-tokens 100000000 \
    --out data/fineweb-qwen3
```

Start `serve.py` once inside an **eight-GPU allocation on a host**. The service discovers all eight assigned devices and launches workers automatically; the client submits one global batch:

```python
from examples.training.text_data import TokenBatches
from localmotion_client import (
    BatchConfig, Memory, Model, Objective, Optimizer, Preparation, ServiceClient, Weights,
)
from localmotion_client.parallelism import data_parallel
from localmotion_client.text import build_candidates

data = TokenBatches("data/fineweb-qwen3", sequence_length=4096, sequences_per_step=512)
model = Model("qwen3moe", config={"preset": "30b-a3b"}, initialize=Weights.random(seed=0))
optimizer = Optimizer("adamw", precision={
    "gradient_dtype": "float32", "opt_state_dtype": "float32", "master_dtype": "float32",
    "parameter_rounding": "stochastic",
})

service = ServiceClient("http://127.0.0.1:8000")
training = service.create_training_client(
    model=model,
    objective=Objective.sum(
        {"tokens": Objective("cross_entropy"), "balance": Objective("moe_balance")},
        weights={"balance": 0.001},
    ),
    optimizer=optimizer,
    parallelism=data_parallel(8),
    batch=BatchConfig(limits={
        "token_capacity": 2097152, "max_sequence_length": 4096, "max_sequences": 4096,
    }),
    memory=Memory(device_gib=20, spill_gib=96),
    prepare=Preparation(candidates=build_candidates(
        microbatch_tokens=[65536], projection_chunks=[0],
    )),
    progress=True,
).result()
```

| Setting | Value |
| --- | --- |
| Model | `Qwen3-30B-A3B`, random initialization |
| Parallelism | 8-way DP (parameters ≥ 2 MiB sharded across workers; smaller ones replicated) |
| Global batch | 512 × 4,096 = 2,097,152 tokens (4 × 64K microbatches per rank) |
| Precision | BF16 parameters; FP32 gradients, master weights, and Adam state |
| Memory budgets | 20 GiB device / 96 GiB spill per worker (768 GiB total spill) |

See [qwen3_30b_dp8.py](../../examples/demos/qwen3_30b_dp8.py) for the complete runnable script and [objective settings](../python/catalog.md#objectives) for MoE load-balancing behavior.

### Run Qwen DP8 in separate allocations

The phase files are `build.lm`, `profile.lm`, `plans.lm` and the optional `plans.html` report.

Use one accelerator for the build and eight matching accelerators for each of
profiling and execution. The build GPU may be a different model with the same
compute capability. Use the same toolchain, numerical settings, LocalMotion
and workload installations across jobs. Profiling finalizes the captured kernels
on the target GPU model. Each worker addresses its assigned device as process-local
device 0.

1. On the build GPU, run `python -m examples.demos.qwen3_30b_dp8 --build-only build.lm`.
   This writes a portable file containing the manifest and all eight logical ranks' Programs.
   The builder captures equivalent DP or EP ranks once and binds the result
   to each rank. Differences in model construction, local inputs, loss
   ownership or build policies get separate captures.
   A Python caller can use `localmotion.prebuild_training("build.lm", **settings)`
   with the same settings it passes to the training client.
2. In the first eight-GPU allocation, start a service with
   `Server(service_root="profile-service", prebuilt="build.lm")`.
   Call `prepared = client.prepare_training(**settings).result()` and
   `prepared.export().result().download("profile.lm").result()`.
   This finalizes and profiles the Programs and measures communication on the
   actual eight GPUs. The service keeps private copies so the build is reusable.
3. On a CPU host, run
   `localmotion.plan_training("profile.lm", "plans.lm", report="plans.html", workers=8)`.
   The bundle contains the selected Plans and their measured executables.
   A compatible LocalMotion or workload revision can replan the same archive.
   The planner checks the installed components' settings and capture layouts
   against the recorded Programs and keeps the profiling revision in the bundle.
   Pass `workers=` to set the CPU search worker count for this allocation.
4. In the next matching eight-GPU allocation, start a fresh service. Upload
   the Plans with `saved = client.artifacts.upload("plans.lm").result()` and
   use `client.create_training_client(plans=saved).result()` to start training.
   The saved bundle supplies its own configuration. A step with
   `runtime_trace=True` returns a trace for each participating rank.

## Use your own token sequences

To submit token IDs directly without the corpus readers:

```python
from localmotion_client.text import text_batch

batch = text_batch(token_sequences)
result = training.step(batch, optim={"lr": 0.0003}).result()
```

- For SFT, pass `loss_masks=assistant_masks` (one boolean mask per original sequence). Only unmasked shifted targets enter the loss denominator; service padding is excluded.
- When splitting one update across multiple `forward_backward()` calls, build `text_batch(...)` once first, then slice the returned list so normalization stays global.
- For custom per-token weights, use `text_datum(tokens, weights=...)` or construct `Datum` records directly.

Next: [Training client](../python/client.md), [Models, optimizers and objectives](../python/catalog.md), or [Advanced usage](../python/advanced/README.md).
