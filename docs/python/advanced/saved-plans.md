# Download and reuse saved Plans

Saved Plans contain captured programs, measurements and selected schedules.
Starting from compatible Plans skips build, measurement and planning. Model
initialization and worker startup still happen. A checkpoint is separate: it
restores trained weights, optimizer state and progress.

## Inspect Plans before initializing training

Use the named setup arguments from the [basic example](../../../README.md), or
an existing preview's resolved configuration:

```python
plans = service.plan_training(config=preview.config, progress=True).result()
plans.report().result().download("plans.html").result()
plans.download("plans.lm").result()

training = service.create_training_client(plans=plans, progress=True).result()
```

`plan_training()` runs build, measurement and planning, then releases its temporary
resources. It publishes all prepared variants and their predicted HTML report
without loading training weights or starting persistent training workers.
Creation from those Plans initializes the workers without repeating preparation.
The report opens offline on your laptop.

Planning returns a future with a `run_id`. After reconnecting to the same session,
`service.get_planning(run_id).result()` retrieves its outcome without repeating
the job. For measurement exports used by laptop sweeps, use the separate
[CPU planning workflow](planning.md).

## Plan on a machine without the checkpoint

Copy `measurements.lm` to the CPU planning host. With the matching workload
components installed, `localmotion.plan_training()` and
`localmotion.validate_plans()` use the recorded model settings and metadata.
Neither needs access to the checkpoint or the Hub. Copy the resulting
`plans.lm` to the client that will start training.

For a model built from a local pretrained directory, Execute uses the recorded
path by default. If the same weights are mounted elsewhere, give the absolute
path visible to the training service and all workers. The client passes it
through without opening it.

```python
training = service.create_training_client(
    plans="plans.lm",
    checkpoint_path="/models/GLM-5.3-Flash",
).result()
```

Only the location changes. Startup still checks the pinned revision and file
manifest. When copying a checkpoint, preserve shard modification times for
the default metadata checks. To identify shards by content across copies with
different timestamps, set `verify_checksums=True` on `Model.from_pretrained`
at Build. This reads every shard to compute its SHA-256 digest.

Use `checkpoint=` separately to resume a saved training state. For a different
compatible initializer, supply the full setup with `plans=` so the service can
check that the captured computation still matches.

## Save a prepared run

After `create_training_client(...).result()`, even before the first step:

```python
training.plans.download("plans.lm").result()
training.plans.report().result().download("plans.html").result()
training.close().result()
service.close()
```

`plans.lm` embeds the resolved configuration, selected schedules and captured
Programs. Identical executable payloads share one entry by SHA-256 and
identical metadata values share a table entry. `plans.html` is the independent
offline inspection page. Execution obtains the dataset from the training client
and the initial weights from the selected initializer or checkpoint.

The reader decodes each distinct schedule once, even when several ranks use
it. Its 16 GiB metadata limit counts what those schedules would occupy if
every reference were written out as JSON. The reader computes that size from
the table entries and keeps the schedules shared in memory.

## Validation before execution

CPU planning verifies the saved schedules and their memory placement. A fresh
service can reuse that result when it reads the same bytes with the same
installed validators and workload contracts. It still checks the live allocation,
including host memory for tracing and spill.

When planning and execution share a home directory and installation, this works
automatically. If you copy a plan to another cluster, you can validate it once
on its head node while waiting for GPUs. This also works with older plans.

```python
from localmotion import validate_plans

validate_plans("plans.lm")
```

The planner and service use the current user's
`~/.cache/localmotion/validated-plans` directory. Set
`LOCALMOTION_PLAN_VALIDATION_CACHE` in both processes to use another private
directory. A cache miss triggers a full check on first use. Compatible plans
can still run after an installation changes.

## Start on one GPU

On the target server, select a visible GPU and start the same `serve.py` used in
the [basic example](../client.md#start-the-service):

```bash
CUDA_VISIBLE_DEVICES=3 python serve.py
```

The service uses physical GPU 3 as its one visible device. From the laptop:

```python
from localmotion_client import SSH, Execution, ServiceClient

service = ServiceClient(ssh=SSH("target-host", 8000))
plans = service.artifacts.upload("plans.lm").result()
training = service.create_training_client(plans=plans).result()

# Or replay the same Plans with Nsight capture enabled (no rebuild required):
# training = service.create_training_client(
#     plans=plans,
#     execution=Execution(profiler={"start_step": 1, "num_steps": 2}),
# ).result()

result = training.step(batch, optim={"lr": 0.0001}, runtime_trace=True).result()
result.traces[0].download_report("traces/runtime.html").result()
training.close().result()
service.close()
```

Capture settings apply to this run. Changing or disabling the Nsight window
preserves the saved plan's bytes and checksum.

`batch` is the caller's next batch, built as in the basic example. Saved Plans
retain the initialization seed or pinned pretrained source. For heterogeneous multi-node
Plans, pass `worker_resources=[Resources(node="fast-node"), Resources(node="slow-node")]`
to bind each logical worker to its target node.

## Reuse distributed Plans on different physical GPUs

Prepare the first run with `BuildCandidates(parallelism=[data_parallel(8)])` as in the
[eight-GPU example](../../examples/qwen-pretraining.md), then
download its Plans and configuration using the same save code above.

On a compatible target host with an assigned eight-GPU allocation, this example
changes the physical ordering of the eight devices:

```bash
CUDA_VISIBLE_DEVICES=7,6,5,4,3,2,1,0 python serve.py
```

Use the same upload and `create_training_client(config=config, plans=plans)` code.
The saved configuration retains eight logical workers, their parameter ownership
and input placement. The service maps those workers onto its assigned physical
devices; the client still submits one global batch. No client process per rank,
`torchrun`, or manual tensor redistribution is needed.

An executable Plan can run on another compatible revision of LocalMotion or
its registered components. Use the ordinary installation on the target host.
The archive records the sources used to build its Programs. On replay the service
resolves the recorded component IDs and checks their settings, input and output
contracts, resource descriptions and Plan admission. A checkpoint that omits
frozen weights requires the initializer that originally supplied those weights. The
target must support the captured GPU architecture and toolchain, memory budgets
and logical parallelism. Predictions retain their original measurements, so
compare a traced step on the new host
with the predicted report before relying on its timing estimate.

Changing GPU count or logical sharding requires compatible target Plans and
checkpoint conversion; that is separate from remapping the same logical workers.
See [checkpoint transfer and resume](service-client.md#uploads)
for continuing trained state across services.
