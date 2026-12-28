# Client workflow

Fine-tune Qwen3.5-9B on UltraChat with the training client. The service builds, measures and plans the run, then starts the workers. The Python client supplies batches, reads losses and saves checkpoints. A remote client needs Python 3.12+, NumPy and `localmotion-client`.

## Start the service

For a single-machine script, [`localmotion.local_client()`](advanced/service-client.md#connection-and-setup)
starts a private service and closes it when the `with` block ends. For a
standalone service, follow the steps below.

Generate a credential on the service host. Use the same value for `LOCALMOTION_TOKEN` on the client.

```bash
export LOCALMOTION_TOKEN="$(openssl rand -hex 24)"
```

For single-node training, save this as `serve.py` on the GPU host and run `python serve.py &`.

```python
from localmotion.server import Server

Server(service_root="runs/service").serve()
```

The service listens on `127.0.0.1:8000`. Set `model_root` when loading local pretrained checkpoints. For multiple nodes, a controller coordinates one `NodeDaemon` per compute node. [Service deployment](advanced/deployment.md)

## Connect to the service

```python
from localmotion_client import ServiceClient

service = ServiceClient("http://127.0.0.1:8000")
```

For SSH, import `SSH` from `localmotion_client` and use `ServiceClient(ssh=SSH("training-host", 8000))`. For an HTTPS endpoint, pass its URL to `ServiceClient`.

To inspect a model before creating a run, pass a `TrainingSetup` to `service.parameter_summary(workload).result()`. The service resolves the model on CPU and returns its trainable and frozen weights, compute precision and optimizer settings. [Inspect a workload on CPU](advanced/build/trainable-parameters.md#inspect-a-workload-on-cpu)

## Create a training run

Use the pretrained Qwen3.5-9B weights, cross-entropy loss and BF16 AdamW. Each worker has a 24 GiB device budget and a 128 GiB spill budget.

```python
from localmotion_client import BatchConfig, Memory, Model, Objective, Optimizer

training = service.create_training_client(
    model=Model.from_pretrained("Qwen/Qwen3.5-9B"),
    objective=Objective("cross_entropy"),
    optimizer=Optimizer(
        "adamw",
        precision={
            "gradient_dtype": "bfloat16",
            "opt_state_dtype": "bfloat16",
            "master_dtype": "bfloat16",
            "parameter_rounding": "stochastic",
            "opt_state_rounding": "stochastic",
        },
    ),
    global_batch=BatchConfig(limits={
        "token_capacity": 65536,
        "max_sequence_length": 8192,
        "max_sequences": 64,
    }),
    memory=Memory(device_gib=24, spill_gib=128),
    progress=True,
).result()
```

| Argument | What it sets |
| --- | --- |
| `model` | Built-in or extension model, config/preset, and initial weights (`Weights.random(...)` or `Model.from_pretrained(...)`). |
| `objective` | Loss to minimize (e.g., `cross_entropy`, `moe_balance`, or `Objective.sum(...)`). |
| `optimizer` | Update rule and precision for gradients, moments, and master weights. Supply `lr` per update. |
| `global_batch` | Limits for each submitted update, including scheduled padding. In the separate-phase API this argument belongs to `plan_training`. Packed text uses `token_capacity`, `max_sequence_length` and `max_sequences`. |
| `memory` | Execution and spill budgets in GiB **per worker**. |
| `build_candidates` | Optional microbatch sizes and [parallelism layouts](advanced/build/parallelism.md). Compare data, expert and context parallelism or combine them in one layout. |
| `progress` | Stream preparation and worker-startup logs while waiting (silent by default). |

To share one workload definition with a separate build job, put the same named
fields in a `TrainingSetup` and pass it as `config=workload`. See the
[Qwen pretraining walkthrough](../examples/qwen-pretraining.md).

Do this once before the training loop. The server builds, measures, plans,
initializes weights and starts workers. The call to `.result()` returns the
ready `TrainingClient`. See the [catalog](catalog.md) for built-in models,
LoRA, freezing and objectives.

## Inspect the plan

Download the offline HTML report before submitting your first batch.

```python
report = training.plans.report().result()
report.download("plans.html").result()
```

Open `plans.html` in a browser to inspect all prepared variants, estimated step times, compute/transfer lanes, chosen recomputation alternatives (**Tasks** view), and GPU/spill memory over time.

## Train and trace an update

Prepare UltraChat using the Qwen tokenizer, then read the tokenized conversations on the client. Queue one batch ahead so upload and packing can overlap the current update. This loop prints each loss and traces the tenth update. [Prepare UltraChat](../examples/client-training.md#prepare-ultrachat)

```python
from itertools import islice

from examples.data.text import ConversationBatches

data = ConversationBatches("data/ultrachat-qwen35", training=training)


def report(result):
    print(result.completed_updates, result.loss)
    if result.traces:
        result.traces[0].download_report("traces/runtime.html").result()


pending_step = None
for step, batch in enumerate(islice(data, 10), start=1):
    next_step = training.step(batch, optim={"lr": 1e-5}, runtime_trace=(step == 10))
    if pending_step is not None:
        report(pending_step.result())
    pending_step = next_step

if pending_step is not None:
    report(pending_step.result())
```

Distributed runs return one runtime report per traced worker. Open a report to compare measured and predicted compute, transfers and memory use. For a continuous capture of updates 2 and 3, use `Execution(profiler={"start_step": 2, "num_steps": 2})`. This selects the lowest global rank on each node. Add `"ranks": "all"`, `"ranks": [0, 3]` or `"nodes": ["node-1"]` to choose which workers to profile. [Plan report guide](advanced/plan-report.md) · [Execution profiler settings](advanced/service-client.md#runtime-tracing-and-profiler-captures)

## Runtime operations

Every call returns a future. A required result can fail publication after the weights have been updated. The failed future reports the confirmed update count, and already-queued dependent steps fail before execution. [Pipelined pretraining example](../examples/qwen-pretraining.md#execute)

| Call | What it does |
| --- | --- |
| `training.step(batch, optim={"lr": 0.0003}).result()` | Forward, backward, and one optimizer update. |
| `training.forward_backward(batch).result()` | Accumulate gradients without updating weights. |
| `training.optim_step(optim={"lr": 0.0003}).result()` | Apply accumulated gradients once. |
| `training.forward(batch).result()` | Evaluate without updating state. |
| `training.save_checkpoint(name="latest").result()` | Save weights, optimizer state, and step count. |
| `training.export_weights(weights="compute").result()` | Save inference weights for [Hugging Face export](advanced/service-client.md#hugging-face-import-and-export) or fresh training. |
| `training.close().result()` | Release the run's workers. |

A batch is a list of `Datum` records. [Data, batches and model inputs](data.md)

- **Per-update controls:** Pass `optim={"lr": ...}` on each `step()` or `optim_step()`. Optional `Optimizer(defaults=...)` supplies fallbacks without mutating defaults across calls.
- **Prepared operations:** By default, setup prepares `step`. See the [split-update workflow](advanced/training-workflow.md) to prepare `forward_backward`, `optim_step`, and `forward` as well.
- **Timings:** `result.execution_seconds` is the slowest worker's execution duration (excluding client staging, upload, queue wait, and report generation). The [live command table](advanced/command-table.md) can display throughput, sequence lengths and selected metrics as calls finish.
- **Batch caps:** `token_capacity` includes scheduled padding (e.g., a 128K cap cannot fit three 64K microbatches).

## Validate a batch

`step()`, `forward_backward()`, and `forward()` validate inputs, limits, and packing locally before uploading. To check a batch without submitting it:

```python
validation = training.validate_batch(batch).result()
print(validation.capacities, validation.scheduled_capacities)
```

Short sequences share prepared buffers automatically; every batch must fit an available layout (including padding) as well as the declared limits. Custom models with a server-side grouping callback return `packing_checked=False` locally while still checking values and limits.

## Evaluate a batch

For a text decoder and cross-entropy, prepare
`operations={"step": ["metrics"], "forward": ["accuracy", "sequence_nll"]}`
when creating the training client. Pass the same token IDs, targets and
optional loss mask as training. Evaluation excludes masked positions and
packing padding. Token weights do not rescale these statistics.

```python
training.validate_batch(batch, operation="forward", outputs="accuracy").result()
counts = training.forward(batch, outputs="accuracy").result().metrics
if counts["valid_tokens"]:
    print(counts["top1_correct"] / counts["valid_tokens"])

scores = training.forward(batch, outputs="sequence_nll").result()
scores.outputs["sequence_nll"].download("nll.lm").result()
```

Each call runs a forward pass. Add the correct and valid counts separately
before dividing across batches. The second call returns one FP32 sum of
negative target log probabilities per sequence in input order. For
per-token target log probabilities, prepare `"logprobs"` instead.

## Export to Hugging Face

With the engine and workload packages installed, convert the trained text model
before closing the connection. For LoRA and partial training, the converter
looks for omitted pretrained weights in the original local directory or the
exact revision in the local Hugging Face cache.

```python
import localmotion

weights = training.export_weights(weights="compute").result()
localmotion.export_huggingface(weights, "hf-final")
```

The converter writes `hf-final` on the machine where you call it. If the base
is unavailable there, pass `base_checkpoint="/models/Qwen3.5-9B"` pointing
to a complete local copy. This also lets you include tokenizer files when
exporting a fully trained model. Make the output
directory available to the service and pass its absolute path to
`Model.from_pretrained("/absolute/path/to/hf-final")` for a fresh run.
For the CPU command, supported families and adapter formats,
see [Hugging Face import and export](advanced/service-client.md#hugging-face-import-and-export).
You can also [move a LocalMotion weight export between services](advanced/service-client.md#weight-exports)
without converting it. To resume the same optimizer and update count, use a checkpoint.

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
- After closing active runs, [preview and delete old checkpoints or weight exports](advanced/service-client.md#reclaim-checkpoint-storage).
- Always call `training.close().result()` before `service.close()` — closing the connection alone leaves the server run active.
- A wait timeout never cancels or retries an update. If disconnected, [reconnect and inspect the request](advanced/service-client.md#saved-plans-and-reconnect).

When finished, release the workers and close the connection.

```python
training.close().result()
service.close()
```

```{toctree}
:hidden:
:maxdepth: 1

advanced/service-client
advanced/command-table
```
