# Compute resources

Normal training uses automatic hardware selection. The service chooses equivalent
assigned GPUs that fit your memory budget; the GPU count comes from your
parallelism configuration. `step()`, `forward_backward()`, `optim_step()` and
`forward()` still receive one global batch or command.

Use these optional setup controls to inspect hardware or choose a pool, GPU type
or particular devices. Start with a connected `ServiceClient` and the training
settings from the [client guide](../client.md). Operators configure machines,
credentials and storage through [service deployment](deployment.md).

## Inspect assigned hardware

```python
hardware = service.list_hardware().result()
print(hardware.summary())
```

The summary lists the service's compute pools, nodes, GPU types, device capacities
and availability. Each node also reports assigned CPU and host-memory capacity,
available host memory and its GPU driver. Device IDs are available in
`hardware.nodes[i].devices[j].id`.

Availability reflects this service's resource claims. Inspection reserves
nothing, and it does not measure bandwidth or predict training performance.

## Choose hardware during setup

`Resources` is separate from model, optimizer and preparation settings:

```python
from localmotion_client import Resources

# Use names reported by list_hardware().
device = service.list_hardware().result().nodes[0].devices[0]
resources = Resources(gpu_type=device.gpu_type)
```

Every field is optional. A pool groups hardware supplied by the service operator;
a GPU-type constraint permits the service to choose any matching devices. To
choose exact devices instead:

```python
resources = Resources(node="node-a", devices=[0])
```

Numeric indexes refer to that node's assigned inventory, not to physical PCI
slots or another process's device numbering. They require `node=`. Stable device
IDs can be supplied instead. The device list must match the logical worker count;
its order determines the mapping from logical ranks to physical devices.

Use `resources=` with `describe_training`, `plan_training`, `prepare_training` or
`create_training_client`. For example, refine an existing setup preview:

```python
preview = service.describe_training(
    config=preview.config,
    resources=resources,
).result()
print(preview.summary())
```

The preview shows proposed workers, per-worker memory budgets and preparation
candidate counts. It creates no GPU workers and reserves no hardware. Busy
devices remain visible so you can inspect the setup before deciding to wait.
The preview selects from the same hardware creation uses, so the workers it
proposes are the ones a run would start on.

Pass both parts of the preview when creating the run:

```python
training = service.create_training_client(
    config=preview.config,
    resources=preview.resources,
    progress=True,
).result()
```

`preview.config` contains portable computation settings. `preview.resources`
retains the selected pool/GPU type and any explicit device constraints. Automatic
selection can use equivalent available devices; an exact selection keeps those
devices. Creation checks availability again and reports its final worker mapping
in the progress log. It fails when resources are occupied unless you explicitly
set `wait_for_resources=True`.

## Inspect Plans before initialization

```python
plans = service.plan_training(
    config=preview.config,
    resources=preview.resources,
    progress=True,
).result()
plans.report().result().download("plans.html").result()

training = service.create_training_client(
    config=preview.config,
    resources=preview.resources,
    plans=plans,
    progress=True,
).result()
```

Planning uses temporary GPU processes for build/measurement, then releases them.
The HTML report contains predicted timelines and memory usage. Training creation
reuses those Plans and initializes the model without repeating preparation.

Resource selectors are not saved as physical placement requirements inside the
computation configuration. [Saved Plans](saved-plans.md) can start on other
compatible devices; target/source checks still apply. Resuming trained weights
and optimizer state additionally requires a checkpoint.

## Multi-node and heterogeneous workers

For a worked two-node example using the same rank map in Measure and Execute,
see [Rank placement across nodes](build/rank-placement.md).

When multiple compute nodes are registered through [node daemons](deployment.md#multi-node-deployment-with-node-daemons),
automatic selection chooses equivalent available GPUs and prefers keeping
cooperating groups on one node when possible. Automatic selection refuses to
mix different GPU types silently.

To place workers explicitly across nodes or mix heterogeneous GPUs, memory
budgets, or batch shares, pass a `workers=[WorkerSettings(...), ...]` list
whose length matches the logical worker count:

```python
from localmotion_client import BuildCandidates, Memory, Resources, WorkerSettings
from localmotion_client.parallelism import data_parallel

training = service.create_training_client(
    model=model,
    objective=objective,
    optimizer=optimizer,
    build_candidates=BuildCandidates(parallelism=[data_parallel(2)]),
    global_batch=batch_config,
    workers=[
        WorkerSettings(
            resources=Resources(node="node-a"),
            memory=Memory(device_gib=24, spill_gib=24),
            input_share=3.0,  # 75% of each global batch on the faster GPU
        ),
        WorkerSettings(
            resources=Resources(node="node-b"),
            memory=Memory(device_gib=16, spill_gib=24),
            input_share=1.0,  # 25% of each global batch on the slower GPU
        ),
    ],
    progress=True,
).result()
```

Each `WorkerSettings` entry may override:

- `resources` — which pool, node, GPU type, or exact device this logical rank uses;
- `memory` — this worker's device and spill memory budget;
- `input_share` — positive relative weight controlling this worker's share of
  each global batch (default `1.0`; normalized across data-parallel partitions
  while preserving exact global-batch loss and gradient weighting);
- `build_candidates` and `build_options` set optional per-worker build overrides.

When you preview first with `describe_training(..., workers=...)`, pass both
`config=preview.config` and `worker_resources=preview.worker_resources` to
`plan_training` or `create_training_client`.

## Name a deployment's pool

The operator may name the assigned local machine or single-node Slurm step:

```python
from localmotion.server import Allocation, Server

server = Server(
    service_root="/local-ssd/localmotion",
    allocation=Allocation.from_environment(pool="lab"),
)
server.serve()
```

Omitting `allocation` uses the current environment and pool `"default"`. This
uses capacity already supplied to the service; it does not request a Slurm job.
