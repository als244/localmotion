# Training client quickstart

Fine-tune Qwen3.5-9B on UltraChat with the Python client. The service coordinates
build, profiling, planning and worker startup. The training loop supplies batches,
records the loss and downloads a trace to compare with the plan.

## Start the service

Set `LOCALMOTION_TOKEN` to a shared secret (32–512 ASCII characters) on both service and client:

```bash
export LOCALMOTION_TOKEN="$(openssl rand -hex 24)"
```

For single-node training, save this as `serve.py` on the compute node and run `python serve.py &`:

```python
from localmotion.server import Server

Server(service_root="runs/service", model_root="/path/to/models").serve()
```

The service listens on `127.0.0.1:8000` and uses its local GPUs directly (`service_root` stores sessions, logs, reports, and checkpoints; omit `model_root` if you do not have local pretrained checkpoint directories). To coordinate **multiple machines** (including heterogeneous GPUs), start the service with `Allocation.controller()` and run a `NodeDaemon` on each compute node—clients connect to the same service endpoint with the same API. See [Service deployment](advanced/deployment.md#multi-node-deployment-with-node-daemons).

## Fine-tune Qwen3.5-9B

First [prepare UltraChat](../examples/client-training.md#prepare-ultrachat) (shared by both Qwen3.5 fine-tuning examples). Then run from the repository root with the same `LOCALMOTION_TOKEN`:

```python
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
    global_batch=BatchConfig(limits={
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
        result.traces[0].download_report("traces/runtime.html").result()
        break

training.save_checkpoint(name="latest").result()
training.close().result()
service.close()
```

- **Remote client over SSH:** On another Linux or macOS machine, install `./packages/client`, set the same `LOCALMOTION_TOKEN`, import `SSH` from `localmotion_client`, and replace `ServiceClient("http://127.0.0.1:8000")` with `ServiceClient(ssh=SSH("training-host", 8000))`.
- **Memory budgets:** `Memory(device_gib=24, spill_gib=128)` sets per-worker execution and spill budgets; leave headroom on the host for runtime overhead and batch staging.
- **Reports:** Open `plans.html` and `traces/runtime.html` locally in any browser (both work offline). To overlap client batch submission with GPU execution, queue the next `training.step(...)` before calling `.result()` on the previous one (see [qwen35_9b_full.py](../../examples/demos/qwen35_9b_full.py)).
