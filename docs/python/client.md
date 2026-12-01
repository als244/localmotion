# Training client

For service startup and a complete Python training loop, follow the
[Qwen3.5-9B client quickstart](client-quickstart.md).

`ServiceClient` connects to a running LocalMotion `Server` and prepares a training run; `TrainingClient` submits global batches, runs updates, and manages checkpoints. The service owns model construction, planning, and durable records—driving local GPUs directly on one machine or coordinating one or more compute nodes through registered `NodeDaemon` processes—using the same client API in both cases. The client needs only Python 3.12+ and NumPy.

See [Text training examples](../examples/client-training.md) for dataset preparation and complete scripts.

## Connection and setup

Set `LOCALMOTION_TOKEN` to the same credential (32–512 ASCII characters) on server and client, then connect locally, over SSH, or via HTTPS:

```python
from localmotion_client import SSH, ServiceClient

# Local server on the same machine:
service = ServiceClient("http://127.0.0.1:8000")

# Remote GPU host through an OpenSSH alias:
service = ServiceClient(ssh=SSH("training-host", 8000))

# Direct HTTPS endpoint:
service = ServiceClient("https://service.example")
```

## Create a training run

Pass model, objective, optimizer, batch limits, and per-worker memory budgets as named arguments:

```python
from localmotion_client import BatchConfig, Memory, Model, Objective, Optimizer, Weights

training = service.create_training_client(
    model=Model(
        "llama3",
        config={"preset": "tiny"},
        initialize=Weights.random(seed=0),
    ),
    objective=Objective("cross_entropy"),
    optimizer=Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "float32",
            "opt_state_dtype": "float32",
            "master_dtype": "float32",
        },
    ),
    global_batch=BatchConfig(limits={
        "token_capacity": 512,
        "max_sequence_length": 128,
        "max_sequences": 4,
    }),
    memory=Memory(4, 1),
    progress=True,
).result()
```

| Argument | What it sets |
| --- | --- |
| `model` | Built-in or extension model, config/preset, and initial weights (`Weights.random(...)` or `Model.from_pretrained(...)`). |
| `objective` | Loss to minimize (e.g., `cross_entropy`, `moe_balance`, or `Objective.sum(...)`). |
| `optimizer` | Update rule and precision for gradients, moments, and master weights. Supply `lr` per update. |
| `global_batch` | Limits for each submitted global batch, including scheduled padding. Packed text uses `token_capacity`, `max_sequence_length` and `max_sequences`. |
| `memory` | Execution and spill budgets in GiB **per worker** (`Memory(4, 1)` = 4 GiB device, 1 GiB spill). |
| `progress` | Stream preparation and worker-startup logs while waiting (silent by default). |

To share one workload definition with a separate build job, put the same named
fields in a `TrainingSetup` and pass it as `config=workload`. See the
[Qwen pretraining walkthrough](../examples/qwen-pretraining.md).

Do this once before the training loop. The server builds, profiles, plans, initializes weights, and starts workers; `.result()` returns the ready `TrainingClient`. See the [catalog](catalog.md) for built-in models, LoRA, freezing, and objectives.

## Inspect the plan

Download the offline HTML report before submitting your first batch:

```python
report = training.plans.report().result()
report.download("plans.html").result()
```

Open `plans.html` in a browser to inspect all prepared variants, estimated step times, compute/transfer lanes, chosen recomputation alternatives (**Tasks** view), and GPU/spill memory over time.

To compare a real step against its predicted Plan, pass `runtime_trace=True` on a single step (adds tracing overhead only to that step):

```python
result = training.step(batch, optim={"lr": 0.0003}, runtime_trace=True).result()
result.traces[0].download_report("traces/runtime.html").result()
```

`traces/runtime.html` works offline, shows measured compute and transfer timings alongside the prediction, and reconstructs memory occupancy on the traced clock (with interpolated timestamps labeled). Distributed runs return one trace per worker. See the [Plan report guide](advanced/plan-report.md) for details.

## Runtime operations

Every call returns a future; call `.result()` to wait.

| Call | What it does |
| --- | --- |
| `training.step(batch, optim={"lr": 0.0003}).result()` | Forward, backward, and one optimizer update. |
| `training.forward_backward(batch).result()` | Accumulate gradients without updating weights. |
| `training.optim_step(optim={"lr": 0.0003}).result()` | Apply accumulated gradients once. |
| `training.forward(batch).result()` | Evaluate without updating state. |
| `training.save_checkpoint(name="latest").result()` | Save weights, optimizer state, and step count. |
| `training.close().result()` | Release the run's workers. |

Key behavior:
- **Batches:** A batch is a list of `Datum` records. For text, `text_batch(token_sequences, loss_masks=...)` builds aligned next-token inputs/targets normalized across all unmasked target tokens in the global batch (excluding padding). Use `text_datum(tokens)` for explicit per-token weights.
- **Per-update controls:** Pass `optim={"lr": ...}` on each `step()` or `optim_step()`. Optional `Optimizer(defaults=...)` supplies fallbacks without mutating defaults across calls.
- **Prepared operations:** By default, setup prepares `step`. See the [split-update workflow](advanced/training-workflow.md) to prepare `forward_backward`, `optim_step`, and `forward` as well.
- **Timings:** `result.execution_seconds` is the slowest worker's execution duration (excluding client staging, upload, queue wait, and report generation). Use it for step time and real token throughput.
- **Batch caps:** `token_capacity` includes scheduled padding (e.g., a 128K cap cannot fit three 64K microbatches).

## Validate a batch

`step()`, `forward_backward()`, and `forward()` validate inputs, limits, and packing locally before uploading. To check a batch without submitting it:

```python
validation = training.validate_batch(batch).result()
print(validation.capacities, validation.scheduled_capacities)
```

Short sequences share prepared buffers automatically; every batch must fit an available layout (including padding) as well as the declared limits. Custom models with a server-side grouping callback return `packing_checked=False` locally while still checking values and limits.

## Save and resume

Save at any completed update boundary, then reuse both the saved Plans and checkpoint to resume without rebuilding or replanning:

```python
checkpoint = training.save_checkpoint(name="latest").result()
plans = training.plans
training.close().result()

training = service.create_training_client(
    plans=plans, checkpoint=checkpoint,
).result()
```

- Checkpoints stay in server storage; call `checkpoint.download("./checkpoint").result()` for a local copy.
- Always call `training.close().result()` before `service.close()` — closing the connection alone leaves the server run active.
- A wait timeout never cancels or retries an update. If disconnected, [reconnect and inspect the request](advanced/service-client.md#saved-plans-and-reconnect).

Next: [Models, optimizers and objectives](catalog.md), or [Advanced usage](advanced/README.md) for preparation tuning, artifact transfers, and custom extensions.
