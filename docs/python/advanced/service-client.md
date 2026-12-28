# Advanced service client

Start with [basic training](../../examples/client-training.md). This reference covers
setup controls, saved Plans, recovery, artifact transfers and diagnostics.
Hardware inventory, optional resource selection and planning before initialization
are covered in [Compute resources](compute-resources.md).
Operator setup and storage are in [Service deployment](deployment.md).

## Contents

- [Connection and setup](#connection-and-setup)
- [Saved Plans and reconnect](#saved-plans-and-reconnect)
- [Preparation and local planning](#preparation-and-local-planning)
- [Runtime operations](#runtime-operations)
- [Results and saved metadata](#results-and-saved-metadata)
- [Metrics and reports](#metrics-and-reports)
- [Downloads](#downloads)
- [Checkpoints](#checkpoints)
- [Reclaim checkpoint storage](#reclaim-checkpoint-storage)
- [Hugging Face import and export](#hugging-face-import-and-export)
- [Weight exports](#weight-exports)
- [Restore and state conversion](#restore-and-state-conversion)
- [Uploads](#uploads)
- [Runtime tracing and profiler captures](#runtime-tracing-and-profiler-captures)

## Connection and setup

For one machine, [local_client](../../reference/engine/service.rst) starts the training service and closes it when the block ends. Pass a persistent directory to keep runs and checkpoints. If you omit `service_root`, download any outputs you need before exiting.

```python
import localmotion

with localmotion.local_client(service_root="runs/experiment") as service:
    print(service.list_hardware().result())
```

Connect to a running endpoint with a client credential in `LOCALMOTION_TOKEN`.
Client and service exchange protocol version 1 and reject any other version.
For listener setup, storage, component packages and local checkpoint lookup, see
[Service deployment](deployment.md). Those operator settings are separate from
the training configuration below.

```python
from localmotion_client import SSH, ServiceClient

# Read the deployment credential from LOCALMOTION_TOKEN, or pass token explicitly.
from localmotion_client import BatchConfig, Memory, Model, Objective, Optimizer, Weights

service = ServiceClient(ssh=SSH(host="training-host", server_port=8000))
preview = service.describe_training(
    model=Model("regression", initialize=Weights.random(seed=0)),
    objective=Objective("weighted_squared_error"),
    optimizer=Optimizer("adamw"),
    global_batch=BatchConfig(limits={"max_examples": 8}),
    memory=Memory(4, 1),
).result()
print(preview.summary())

training = service.create_training_client(
    config=preview.config,
    resources=preview.resources,
).result()
pending = training.step(global_batch, optim={"lr": 0.001})
request_id = pending.request_id
pending.accepted().result()  # Server acceptance, beyond the client input copy.
result = pending.result()
print(result.completed_updates, result.loss)
training.close().result()
service.close()
```

Use `pending.add_done_callback(callback)` to observe completion without waiting.
The callback receives the completed future, including on failure, and should
return promptly. It can record a client completion timestamp independently of
when the training loop consumes the result. `result.execution_seconds` measures
server worker execution; client submission/completion timestamps also reflect
upload, queueing and result delivery.

The setup keywords are documented in the [client guide](../client.md#create-a-training-run).
They describe the model, objective, optimizer, global batch limits and memory budget. Components must already
be installed on the server. Omitted initialization remains omitted; a preview
does not choose fresh weights. You can pass the same values as a
`TrainingSetup` object with `config=`, or pass `preview.config` to reuse the
resolved settings. The preview reports physical geometry
cases and eligible/rejected schedules; capture expansion and reuse can change
the actual build work. It contains no fabricated benchmark or task count.

Use `ServiceClient(base_url="https://service.example", ...)` for a direct
connection. Loopback HTTP supports an existing or SDK-managed SSH forward.
`session_id` identifies the caller's record session and defaults to a new opaque
ID. SSH uses ordinary OpenSSH aliases, keys, host verification and jump settings.
Neither connection path starts a server or requests a GPU allocation.

Futures support `.result(timeout=...)`, `.exception(timeout=...)` and `.done()`.
A wait timeout does not cancel work or retry a mutation. `cancel()` returns false.
`close()` or leaving the context ends connection work and releases the owned SSH
forward; it does not stop accepted server work or close a training run.

`Execution(idle_timeout_seconds=...)` optionally releases idle workers. The default
is `None`, with no idle expiry. The timer runs only while the request queue and
input staging are empty, after worker initialization and after work finishes.
Inspection, duplicate queries and writer reattachment do not extend that timer.
Expiry records `idle_timeout` on the stopped run and preserves saved results and
artifacts. It does not save a checkpoint or apply pending gradients; resume from
a saved checkpoint in a new run.

`Execution(reject_overbudget=False)` is the default: external or whole-process
GPU memory overruns are reported. Set it to `True` to reject those overruns.
Pool bounds, preparation memory admission and the scheduled token cap remain
enforced in either mode.

`Execution(max_staging_bytes=2 << 30)` sets the default 2 GiB bound for host input
snapshots, validation and packing workspace. This is separate from GPU and spill
budgets. It is an accounting limit; small requests do not allocate 2 GiB. Explicit
smaller bounds are checked during preparation. Binary batch metadata permits up
to 64 MiB, with actual storage still charged to the staging budget.

## Saved Plans and reconnect

See [download and reuse saved Plans](saved-plans.md) for single-GPU and distributed
examples, including selecting different physical GPUs on the target service.

Creation accepts raw setup keywords directly, or `config=preview.config`.
`plans=training.plans` with the same computation settings skips preparation.
The explicit initializer may select different random weights or another compatible
pretrained/artifact source. The server rechecks the captured programs, schedules
and resource limits, then retains a new immutable bundle recording that source;
the original Plans remain available. This performs no build, measurement or search.
To resume, supply
`service.create_training_client(plans=training.plans, checkpoint=checkpoint)`.
The client reads the saved configuration as bounded metadata; it does not download
or decode executable Plans. The server validates every rank before initialization
and loads the checkpoint directly. A partial checkpoint opens only its recorded
frozen-base source; a full checkpoint does not need the old fresh-weight source.
By default, partial checkpoints and weights exports can restore across model-code
changes. To require the same installed model code as the saving run, pass
`execution=Execution(verify_restore_model_code=True)` when creating the
training client. The setting also applies to later `training.load_checkpoint()`
calls on that run.
The new run starts at the saved update count with a new history and a durable
parent-checkpoint reference. Setup defaults remain the saved configuration's
defaults; per-call overrides in the checkpoint do not replace them.
The creation future exposes its
`session_id` and `run_id` before readiness. Reconnect using the same session ID
and `service.get_training_client(run_id).result()`. Writable reattachment fences
the earlier writer; `read_only=True` permits inspection without takeover.

## Preparation and local planning

If a worker fails to start, the creation error identifies its rank, node and the startup phase. The service includes the exit code or signal and a bounded stderr excerpt when available. A timeout means the service did not receive the expected reply before the startup deadline.

Pass `progress=True` to `create_training_client`, `plan_training` or `prepare_training` to display
the existing worker logs as preparation runs. The same option on
`get_training_client`, `get_planning` or `get_preparation` displays retained logs after reconnect.
Each worker records UTC timestamps, rank/process identity, nested operation starts,
completions, failures and elapsed host durations. Build output identifies candidate
shapes and policies, CPU/compiler thread settings, graph capture, stage construction,
task compilation and kernel finalization. Measurement shows task names, cache reuse,
measured GPU durations and workspace. Planning shows each layout and ordering,
estimated execution time, retained variants and shared memory requirements,
followed by validation and archive-writing phases. Operation durations are host
wall times, separate from the GPU timings used for planning. No periodic messages
or estimated completion percentages are emitted.

Display is optional and defaults to silent. Logs remain in the service after a
disconnect or creation failure. Reads use bounded byte cursors, including across
UTF-8 boundaries; the display reports when a stream reaches its configured log
limit. A display failure does not cancel or recreate accepted server work.

The workload preset supplies candidate shapes and packing rules. Use
`build_candidates` to override the shapes, parallelism or stage policies.
For text, a microbatch size is a token capacity and can hold several
sequences. The preview exposes the resolved choices in
`preview.config.preparation`. [Advanced Build](build/index.md) ·
[Data, batches and model inputs](../data.md)

To run Build and Measure together through the service, pass the resolved
configuration from the preview. The service releases the GPUs when measurement
finishes. This path can omit initial weights.

```python
prepared = service.prepare_training(config=preview.config).result()
prepared.export().result().download("measurements.lm").result()
```

For separate allocations, build on the login machine and call
`service.measure_training("builds.lm", "measurements.lm")` on the target GPUs.
The CPU planner accepts the resulting file from either workflow.
[LocalMotion Pipeline](../phases.md) · [Advanced Plan](planning.md)

Passing `external_headroom_bytes=768 << 20` on the service call reserves additional GPU memory
for each worker during measurement. This reserve is
included in fixed device overhead and the total device budget. Omission inherits
the installed preset, then the engine default of 512 MiB; explicit zero is kept.
The resolved setup records the value and its origin.

Pass `reuse=prepared.reuse` with the desired phase options
to reuse compatible measured cases in a new preparation or training run. For
example, change device/spill budgets or schedule counts and initialize training
from the original captures. Exact capture identities select reusable builds;
measurement controls and worker headroom must also match to reuse measurements. Communication and
overlap additionally require the same complete capture inventory and physical
assignment within the same service allocation. Changed cases are prepared through
the ordinary phases. The new run records its source and copied file checksums;
phase workers recheck target/toolchain compatibility before planning. Reuse requires
a completed preparation owned by the authenticated caller.

Use the CPU planner to produce executable plans from measured measurements and
compare budgets or named transfer rates. [Offline planning example](offline-sweeps.md)

### Submitting a numeric proposal to the original service

With the optional CPU planner installed, load the export and submit selected
schedules through the ordinary artifact and creation methods:

```python
from dataclasses import replace
from localmotion import PlanningInputs

inputs = PlanningInputs.load("measurements.lm")
config = replace(
    preview.config,
    preparation=replace(preview.config.preparation, reuse=prepared.reuse),
)
proposal = inputs.plan(config=config)
reference = proposal.write("local-plans.lm")
uploaded = service.artifacts.upload("local-plans.lm", reference=reference).result()
training = service.create_training_client(config=config, plans=uploaded).result()
```

`inputs.sources[key].measurements` returns an editable copy. Pass edited copies as
`measurements={key: costs}` and edited `CommunicationInfo` records as
`communication={key: costs}` to `inputs.plan`. Changed task timing requires
`metadata["duration_kind"] = "estimated"`; changed communication timing requires
`metadata["timing_kind"] = "estimated"`. Resource-phase durations must still sum
to the task duration. Original files and measured memory facts stay unchanged.
Use `candidates=[...]` to select exported alternatives explicitly; omitted
candidates cannot be recovered through hidden preparation or search.

The proposal contains numeric measurements and schedule metadata, with no executable
binaries. The server obtains code from the authenticated preparation, checks
Program identity, schedule replay, input coverage and joint memory admission,
then publishes the ordinary executable Plan bundle in `training.plans`. Timing
edits and their measured values are retained as preparation evidence. That bundle
uses the existing saved-Plan/checkpoint resume path. Local proposals
require the same measured capture inventory and physical assignment in the same
service allocation; new shapes/counts or target calibration need another export.

After disconnecting, reconnect to the same session and call
`service.get_preparation(pending.run_id).result()`. This only queries the original
job; it never repeats measurement. A timeout or client disconnect leaves accepted
server work running. Restarted unfinished jobs are reported as stopped.

## Runtime operations

Each call below returns a future. Setup has already selected the model, objectives,
supported operations, input limits, precision and memory budgets; the runtime loop
only supplies inputs, per-call controls and consumes results.

| Method | Effect |
| --- | --- |
| `step(global_batch, optim=None, loss_params=None, grad_scale=1, outputs=None, runtime_trace=False)` | Forward, backward and one optimizer update; requires no open accumulation. |
| `forward_backward(global_batch, loss_params=None, outputs=None, runtime_trace=False)` | Add this batch's gradients to the current accumulation, without an optimizer update. |
| `optim_step(optim=None, grad_scale=1, runtime_trace=False)` | Apply the accumulated gradients once, then clear the accumulation. |
| `forward(global_batch, outputs=None, mode="evaluation", loss_params=None, runtime_trace=False)` | Evaluate/predict without an optimizer update; evaluation mode preserves training state. |
| `discard_gradients()` | End the current accumulation without applying an update. |

`global_batch` is a sequence of `Datum` records. Per-call controls are keyword-only.
`optim` and `loss_params` override installed optimizer/objective defaults for this
call. They do not rewrite the saved configuration. An objective may expose
multiple named terms through `Objective.sum(...)`; its per-term controls retain
their names. See [component hooks and objective composition](components.md).

Normalization is explicit. For an additive objective that sums one loss per
record, either call `step(batch, grad_scale=1 / len(batch))`, or submit all pieces
with `forward_backward(piece)` and then call
`optim_step(grad_scale=1 / len(batch))`. Apply that final scale once for the complete
update. For token-mean loss, use the total number of valid target tokens instead.
The engine does not infer either denominator. Objectives with microbatch-dependent
statistics, such as MoE balancing, can have different whole/split trajectories.
Artificial padding is excluded from the balancing objective by default, while
every scheduled padding position still counts toward the hard token cap.

Training batches with no loss participation are rejected before execution. Use
an explicitly prepared `forward()` operation for output-only work. Individual
masked records are allowed within a participating batch; zero-valued losses or
gradients from valid data still constitute an update. Finish
an accumulation with `optim_step` or `discard_gradients` before starting a complete
`step` or saving a checkpoint. Closing a run does not apply pending gradients.

Other runtime methods are `save_checkpoint`, `export_weights`, `load_checkpoint`
and ordered `close`, all returning futures. Input arrays and controls are copied
before the submission returns. Bounded staging/pending counts
apply backpressure, and snapshots that cannot fit fail promptly. When earlier
requests still hold the service's input staging, the service waits for room for
up to half of the exchange's time and then refuses the upload as busy; the
client checks that the request still waits for its input and sends the same
input again. Earlier pending
requests become explicit dependencies, so a rejected backward contribution cannot
be silently omitted from an already submitted optimizer update. Any other
transport error blocks new submissions on that handle: inspect the saved IDs and
explicitly reattach. `training.requests.status(id).result()` queries lifecycle state;
`.get(id).result()` retrieves the original outcome without resubmission.
`.get(id, timeout=seconds)` bounds that wait, counted from the call: past it
the future fails with `TimeoutError` and stops polling, while the request
continues on the service. Without `timeout`, the wait lasts until the request
ends; `result(timeout)` on the future only stops the caller's wait, not the
poll behind it.

## Results and saved metadata

`training.get_config()` returns the cached immutable configuration. Tensor results
are handles in `result.outputs`; their `.download(path).result()` is explicit.
The durable outcome remains in `result.record`. A `TrainingRequestError` preserves
the server's failure record, including known execution effects and accumulation.
When its `failure.state_valid` is false, the run's live training state is lost:
the run then accepts only `close`, and every request submitted afterwards,
`load_checkpoint` included, fails with `state_unavailable`. Continue in a new run with
`service.create_training_client(plans=training.plans, checkpoint=checkpoint)`.

`training.plans.summary().result()` reads saved metadata, including the selected
operation/batch candidates and rank Plans, chunk/policy choices, representative
inputs, coverage, memory and simulated timings. Each page contains at most 32
rows and fits the same bounded metadata format. Continue explicitly with
`.summary(page=result.next_page).result()` until `next_page` is `None`. Rows have
a `kind` and immutable `values`. These reads do not load the full bundle, run the
planner or issue a training operation; they remain available after worker close
and server restart. `.plans.download(path).result()` explicitly exports the full
bundle. Simulated durations are estimates for the recorded representative inputs,
separate from observed training latency.

`saved = training.plans.save(name="baseline").result()` gives the stored bundle
a run-local name and returns an immutable Plan handle. It copies no weights or
bundle data and does not enter the training queue. Plan names are independent
of checkpoint names. Saving the same name again is idempotent.
After reconnecting with the same `session_id`, retrieve it with
`service.get_plans(run_id, name="baseline").result()`. Both operations work after
worker close and service restart, without acquiring a writer or GPU. Pass the
handle as `plans=saved` when creating another compatible training run; supply
explicit initialization or a checkpoint as usual. Downloads remain explicit.

An immutable artifact reference can be attached to the current connection with
`service.artifact(reference)`. Its `.download(local_path).result()` streams and
verifies bytes into a new local file. Existing files are preserved; a failed
transfer removes its partial destination. Tensor data is never implicitly loaded
by a metadata result.

## Metrics and reports

`training.metrics.query(after=0, limit=100).result()` reads retained scalar outcomes
without contacting workers. `service.get_metrics(run_id, ...)` provides the same
inspection after reconnect or service restart, without loading a training client.
Each record has its request identity, history, completed update count, loss and
objective metrics. Failed requests remain visible. If required tensor
publication fails after scalar collection, the terminal failure and metric history
retain the verified loss and metrics alongside the confirmed execution effect and
counters. Unavailable scalars stay absent, including a crash before the terminal
record commits. Queries preserve the collected values and perform no averaging.

If every rank applies an update but its required result cannot be published,
the step future reports `publication_failed` and the confirmed update count.
Already-queued steps that depend on it fail before execution. Once their futures
settle, a newly submitted step continues from the updated weights if the run is
still valid. An unknown worker execution outcome stops the run.

Pages contain `records`, a fixed journal boundary `through`, and an optional
`next_cursor`. Follow `next_cursor` while keeping the same `through` to finish that
snapshot. For a later live poll, start after the completed snapshot's `through`.
Cursors follow durable completion order, so an earlier submitted request that
finishes later is still returned. Restored update counters may go backward;
journal positions remain increasing and histories stay distinct. Page limits are
1–128 records and the existing metadata byte/node bounds can shorten a page.
Inputs and tensor outputs are not downloaded or logged by this query.

`training.metrics.export_jsonl("metrics.jsonl").result()` streams a fixed snapshot
to a new local file. Each line is one `MetricRecord` as an ordinary JSON object,
keyed by its field names; read a line with `json.loads`. Optional `after`,
`through` and `limit` have the same meanings as the query. Export keeps one bounded
page in memory, preserves existing files and removes its incomplete destination
on failure. Later results do not change the chosen snapshot; another explicit
export can start after the last exported record's `position`.

Record evaluation or reward scalars with
`training.log_metrics({"eval/reward": reward}, request_id=result.request_id).result()`.
The request must already have a completed or failed outcome. The saved
annotation keeps that request's original history and update count, even if the run
has since restored an earlier checkpoint. Queries and JSONL include these entries
with `source="caller"`; automatic measurements use `source="engine"`. Caller
values cannot replace engine values or supply objective loss.

Annotations have their own journal positions, so late metrics appear in later
polls without changing earlier snapshots. Identical values for the same request
have a stable annotation ID; explicitly repeating the call after a lost reply is
idempotent. An optional `metric_id` names an immutable annotation within that
request and rejects different values under the same ID. Each call accepts up to
128 finite numeric scalars with names of at most 256 characters. This metadata
operation works after worker close or restart, including through a read-only
training handle, and requires the authenticated run owner. It does not submit a
training operation, change counters or contact a tracker.

`summary = training.report(format="html").result()` creates a stored summary of
the retained loss, metrics, request outcomes and history/update identities.
`summary.download("training.html").result()` explicitly downloads it; `format="json"`
produces a structured version. Both include the fixed snapshot and saved Plan
reference and preserve caller annotations separately from engine measurements.
Report creation works after worker close or service restart and never executes a
model. Its `after` and `through` arguments use the metric query boundaries.

Reports default to limits of 10,000 records and 64 MiB. The byte ceiling is admitted
against available artifact storage before rendering. Exceeding either limit fails
without publishing a partial report; choose an explicit smaller range or increase
`max_records` (up to 100,000) and `max_bytes` (up to 1 GiB). Repeating identical
settings for the same fixed snapshot retrieves the same immutable artifact.

## Downloads

For large files, use `artifact.download(local_path, resume=True).result()` from
the first attempt. An interrupted transfer retains bounded progress metadata and
partial bytes in `<local_path>.localmotion-download`. After reconnecting, attach
the same reference with `service.artifact(reference)` and explicitly repeat the
download with `resume=True`. The client verifies the retained prefix before
requesting the remaining bytes and checks the complete file checksum before
publishing the destination. No exchange retries automatically. Changed references,
corrupt prefixes and concurrent writers are rejected; existing destination files
are preserved. The client removes its partial directory after success.
A local file failure during a download, such as a full disk, is raised as
that `OSError` rather than as a transfer failure; with `resume=True` the
progress written before it is kept.

## Checkpoints

A checkpoint save occupies the same ordered stream as training. Finish an open
accumulation with `optim_step` or `discard_gradients` first. Later updates wait for
the complete checkpoint to commit; a completed save does not increment the update
counter. Reusing `name` updates a run-local alias while preserving older generations.

```python
pending = training.save_checkpoint(name="step-50", metadata={"data_cursor": 50})
checkpoint = pending.result()
print(checkpoint.id)
manifest = checkpoint.manifest().result()  # Small verified metadata only.
restored = training.load_checkpoint(checkpoint.id).result()
print(restored.metadata["data_cursor"])
training.close().result()
checkpoint.download("./step-50").result()  # New local directory, after worker exit.
```

`training.close().result()` waits for ordered worker shutdown and release of the
run's owned resources, so a new run can immediately request that capacity. A
timeout stops only the caller's wait. The accepted close is neither cancelled nor
resubmitted; its durable request status can report completion while the close
future is still waiting for resource cleanup.

`weights="master"` is the default; `weights="compute"` selects compute-precision
values under the existing checkpoint reconstruction rules. Caller metadata is
frozen before submission and returned in the manifest. The save future preserves
its request identity and `.accepted()` observation. Request lookup exposes the
same handle as `training.requests.get(request_id).result().checkpoint`.

## Reclaim checkpoint storage

Each checkpoint or weight export can contain up to 128 rank archives plus
its manifest. Keep the handles returned by successful saves. Call
`training.close().result()` on all active runs under this account and finish
transfers before cleanup. To keep the two most recent saves,
collect handles in submission order and preview the others.

```python
for old in saved[:-2]:
    print(old.id, old.delete(dry_run=True).result())
```

Review the IDs and byte counts. To delete those generations permanently, run
the following while the account is still idle.

```python
for old in saved[:-2]:
    old.delete().result()
```

The same methods work for weight exports. Deletion removes the manifest,
its names and unshared rank files. Setup files stay in service storage.
A retained generation that depends on this one blocks removal. A repeated
delete returns zero if the exact generation is already gone. Request history
still records the original reference. Its bytes are unavailable after removal.
A name reused by a later save continues to point at that newer save.
Local downloads are unaffected. There is no automatic deletion by default.

## Hugging Face import and export

Use `Model.from_pretrained` for a supported Hugging Face checkpoint. For a
local directory, use its absolute path on the training service. Enable
`verify_checksums=True` to pin the contents of the base weights when moving
between filesystems. After training, convert on a CPU machine with the
engine and workload packages installed.

```python
import localmotion
from localmotion_client import Model

model = Model.from_pretrained("/models/qwen3", verify_checksums=True)
# Use model when creating the training client and train normally.
weights = training.export_weights(weights="compute").result()
localmotion.export_huggingface(weights, "hf-final", base_checkpoint="/models/qwen3")
```

A handle downloads into temporary storage under the output parent. To convert
a previously downloaded [weights directory](#weight-exports) instead, pass its
path as the first argument, or use the same converter from a shell.

```bash
python -m localmotion.export_hf weights-final hf-final --base-checkpoint /models/qwen3
```

Load the result with `Model.from_pretrained("/absolute/path/to/hf-final")`
or a reader that supports that text architecture and tensor layout. For
architectures supported by Transformers, use
`AutoModelForCausalLM.from_pretrained("hf-final")`. The converter
never uploads to the Hub. It verifies the source archives, reconstructs each
tensor across ranks and writes safetensors in a new directory. Allow host
memory for a shard, the largest parameter and conversion workspace. Set
`max_shard_bytes` to change the 5 GiB target. A larger tensor stays together.

- Supported text decoders include Llama 3, OLMoE, Qwen3, Qwen3 MoE,
  Qwen3.5, Qwen3.5 MoE, Qwen4 MoE, GLM-5.3, GLM-5.3-Flash and Inkling 2 Mini.
  Qwen3.5 uses zero-centered norms. Vision towers and auxiliary prediction
  heads are outside the text export. Check support for the exported model type
  in your serving runtime, especially `qwen4_moe_text`, `glm_moe_dsa`,
  `glm5_next_text` and `inkling2_loop_text`.
- The output uses floating-point weights. GLM native 128 × 128 block FP8
  weights and Inkling NVFP4 and MXFP8 expert banks expand to BF16 before
  LoRA merging. GLM also writes dense routed experts in BF16 when exporting
  FP32 masters. Allow additional disk space for the expanded model. Quantized
  execution can give different logits. Other encoded formats, including
  Qwen FP8 checkpoints, are unsupported.
- When the export omits pretrained tensors, the converter uses an explicit
  `base_checkpoint` first. Otherwise it checks the original absolute path
  for a local model or the exact pinned revision in the local Hub cache
  for a Hub model. It verifies the recorded files and never downloads a base.
  Training workers can use temporary storage, so the export machine may need
  a separate copy. Supply a complete local directory if the cache is missing
  any shards. Metadata-pinned local shards require matching modification times.
  Tokenizer files, special token IDs and generation settings are copied when
  available. For a full export, supply `base_checkpoint` to include them.
  Frozen parameters from a recorded random initializer can be regenerated.
  If the recorded frozen initializer itself is a LocalMotion artifact, Hugging
  Face export cannot reconstruct it. Supplying `base_checkpoint` does not
  replace that initializer.
- LoRA defaults to a merged model, including split projections and shared
  expert factors. For a pretrained model with only direct linear projections
  adapted at a common rank and alpha, use `merge_lora=False` or `--adapter-only`
  to write `adapter_config.json` and `adapter_model.safetensors`.
  Load that directory on the matching base with
  `PeftModel.from_pretrained(base, "adapter")`.
  Merged low-precision weights can round differently during inference.

## Weight exports

`training.export_weights(name="inference").result()` returns a separate
`WeightsHandle` for inference or adapters. It uses the same ordered completed-update
boundary, authoritative `weights="master"`/`"compute"` selection, metadata ownership
and atomic rank publication. It reads only model weights and persistent buffers;
optimizer, gradient, RNG and execution-temporary payloads are excluded. Verified
unchanged frozen parameters are represented by the exact base dependency. Modified
frozen state remains in the export; without known base provenance all model weights
are retained.

The supported `format="localmotion"` records logical tensor names, tied views and
owned shard coordinates. Export accepts this format; unsupported formats fail
before worker execution. The result has
`.manifest()` and explicit `.download(path, resume=True)` methods, and a downloaded
directory can be copied with `service.artifacts.upload(...)`. It can be inspected
after workers close. Request lookup exposes `.weights`, while `.checkpoint` is
absent. An inference export cannot be passed to `load_checkpoint` or used for
optimizer resume.

Use an owned export as `Model(..., initialize=Weights.artifact(weights.id))` to
start fresh training from its model values. The server checks its dependencies,
maps the saved tensors to the new Plans and verifies every worker's archive before
initialization. Optimizer moments, gradient buffers and controls use fresh defaults;
RNG streams use the new run's `Execution.seed`, and its update count starts at zero.
Partial exports retain their exact frozen-base dependency. Complete exports need
no historical weight source. Derived buffers, such as rotary position tables,
are recreated from the installed model. Custom artifact formats still
use the installed model's initializer.

To move weights between services, download the directory and upload it as a unit.
The client includes `configuration.json`, `plans.lm` and any artifact-backed
`frozen-base.lm` alongside the rank files. The source Plan describes which slices
each rank stored. A new run can use a different compatible layout. If the export
omits weights from a pretrained model, make that pinned base available on the
destination. Treat the directory as private since it includes model and setup metadata.

```python
from localmotion_client import Weights

weights = training.export_weights(name="final").result()
directory = weights.download("weights-final", resume=True).result()
copied = other_service.artifacts.upload(directory).result()
initializer = Weights.artifact(copied.id)
```

Older directories with only the rank files and manifest still require separate
transfers of the original setup artifacts. Training checkpoints continue to use
the [checkpoint transfer procedure](#uploads).

For the same computation, reuse the saved Plans and change only initialization:

```python
from dataclasses import replace
from localmotion_client import Weights

weights = training.export_weights().result()
plans = training.plans
config = training.get_config()
config = replace(config, model=replace(
    config.model, initialize=Weights.artifact(weights.id)
))
training.close().result()
fresh = service.create_training_client(config=config, plans=plans).result()
```

## Restore and state conversion

`load_checkpoint` accepts an immutable ID or run-local name. Ordered acceptance
pins the name to an immutable checkpoint, exposed by the future's
`accepted().result().checkpoint`; moving the name later cannot retarget the load.
The server checks the complete rank set and dependencies, verifies delivered files,
and validates every worker's native state layout before releasing any restore.
An open accumulation must be optimized or discarded first. A confirmed load
restores the saved update count and starts a new history while request sequences
continue increasing. `result.metadata` contains the saved caller metadata.
Validation failure preserves state; failure after worker release invalidates it,
and the run then accepts only `close`.
Publication failure reports the confirmed restore count and history without replay.

Directory download verifies each immutable rank file, streams serially and writes
`manifest.json` after the rank files. It does not overwrite existing destinations.
A failed download leaves the committed server checkpoint available and does not
repeat training or saving. Plans and frozen-base dependencies are separate
artifacts; downloading the checkpoint does not implicitly copy them. Saves omit
frozen parameters only when every prepared Plan proves their storage unchanged.
The manifest's `info.frozen_base` records the exact resolved initializer, installed
model source and optional weights artifact. Trainable weights, persistent buffers
and mutated frozen storage remain in the rank files. Restore checks the model
settings, required artifacts and rank tensor layouts, then fills omitted parameters
from the recorded base. Later saves retain that base identity. Loading a full
checkpoint clears omission provenance. In-place restore requires compatible native
state ownership. New-run resume can convert compatible logical state into a new
Plan family before starting workers; preparation reports a `converting` stage.
The run keeps the selected source in `parent_checkpoint` and records the actual
startup artifact in `initial_checkpoint`. Converted manifests record their source
checkpoint, source Plans, logical state identity and conversion version. Conversion
preserves optimizer state and weight selection, and rejects incompatible state.
Worker checkpoints also retain Python, NumPy and Torch default generator state.
Fresh runs initialize those streams from `Execution.seed`; restores use the saved
seed and state. Evaluation calls advance separate evaluation streams, leaving
training randomness unchanged. Compatible conversion
preserves each matching logical stream. New streams use versioned seed derivation
from the saved seed, restore identity and logical stream, recorded in
`manifest.info.conversion.randomness`. Physical GPU identity does not affect seeds.
Custom model-owned generators still require explicit registered state support.

`checkpoint.download(path, resume=True)` retains an incomplete directory with its
checkpoint identity and completed/partial rank files. Repeat the call explicitly
after reconnecting. Completed ranks are verified locally and need no second
download; partial ranks use the same verified suffix transfer. `manifest.json`
appears only after every rank is complete. A directory with unrelated content or
a completed manifest is preserved and rejected as a new destination. With the
default `resume=False`, a failed download removes this attempt's incomplete copy. Resumable downloads use local file locking to prevent concurrent writers.

## Uploads

Upload a local file, downloaded checkpoint or [weight export](#weight-exports) with
`service.artifacts.upload(path).result()`. The returned handle refers to a saved
artifact; uploading does not start workers or restore training state. File paths
refer to the laptop. Keep the files unchanged until the future finishes.

Uploads send bounded chunks and retain verified progress on the server. After a
failed connection, call `upload` again explicitly, including from a new client.
It verifies the retained prefix and continues from the acknowledged offset;
exchanges are never retried automatically. A checkpoint directory keeps its exact
rank references and registers its manifest after every rank is committed. Completed
files are verified locally on retry and need no second upload.

```python
copied = other_service.artifacts.upload("./step-50").result()

# Copy setup dependencies explicitly, preserving their recorded identities.
for reference in (manifest.info.configuration, manifest.info.plans):
    path = f"./dependencies/{reference.id}"  # Existing local parent directory.
    service.artifact(reference).download(path).result()
    other_service.artifacts.upload(path, reference=reference).result()
```

Use `reference=...` when an existing manifest refers to that immutable artifact
ID, or to preserve the original checkpoint ID. Without it, standalone files use
a content-derived ID. Copying a checkpoint alone does not copy configuration,
Plans or a frozen base. Missing setup dependencies are reported before workers
start. Upload registration verifies file checksums and the complete rank set;
normal setup/restore still checks executable Plans and tensor compatibility.
For native resume with the copied Plans, `create_training_client(plans=plans,
checkpoint=copied)` reads defaults from the checkpoint's recorded configuration;
generated Plan summary pages do not need to be copied. Selecting different target
Plans uses their saved configuration, or the explicit `config` supplied by the
caller.

## Runtime tracing and profiler captures

Pass `runtime_trace=True` to a compute call to record that invocation. Its
`result.traces` contains downloadable ZIP handles, one per participating worker.
Each archive contains a request/Plan/rank/update association in `manifest.json`,
the existing `step.json` diagnostic view, and its `step.events.npz` event columns.
The artifacts remain downloadable after the training client closes.

Each trace also includes a standalone `report.html` comparing measured execution
with the exact saved Plan used by that invocation:

```python
from pathlib import Path

result = training.step(batch, optim={"lr": 0.0003}, runtime_trace=True).result()
for worker, trace in enumerate(result.traces):
    name = "runtime.html" if worker == 0 else f"runtime-rank{worker}.html"
    trace.download_report(Path("traces") / name).result()
```

Each worker starts its device timeline after preparing the recorder. For a Plan
with collectives, participating workers first rendezvous so the first collective
measures execution after all recorders are ready. The HTML reports the duration
on the selected rank. For steady-state throughput, divide the tokens processed
over several ordinary updates by the sum of their `result.execution_seconds`.
Each update's duration uses the slowest participating worker.

The HTML labels the measured and predicted clocks. Memory curves reconstruct
object lifetimes using traced timings; interpolated lease times and transfers
without timing evidence remain explicit. The device timeline excludes client
upload and report generation. `download_report` streams the verified archive
through a temporary local disk file, then copies only its bounded HTML member;
the laptop needs no engine or plotting libraries. Downloads do not overwrite
existing files. Use `trace.download("trace.zip").result()` for raw diagnostics.
If HTML rendering fails, `report_issue.json` records the reason and the raw trace
remains available; `download_report` raises that error without replaying training.

Optional trace assembly or publication failures appear in
`result.artifact_issues`; a confirmed update still succeeds and must not be
repeated. Required execution or cleanup failures retain their ordinary failure
semantics. Tracing is opt-in and its overhead belongs to that call.

Configure an execution profiler at run creation with
`Execution(profiler={"start_step": 2, "num_steps": 2})`.
This collects updates 2 and 3 in one continuous trace on the lowest global
rank of each node. The service uses the actual worker placement. For example,
with ranks 0–7 on `node-0` and 8–15 on `node-1`, the default captures 0 and 8.

| Profiler settings | Global ranks captured in this example |
| --- | --- |
| `Execution(profiler={})` | 0 and 8 |
| `Execution(profiler={"ranks": "all"})` | 0–15 |
| `Execution(profiler={"nodes": ["node-1"]})` | 8–15 |
| `Execution(profiler={"ranks": [0, 11]})` | 0 and 11 |

Choose either `nodes` or `ranks`. Node IDs must belong to this run.
Given the node ID of each worker in global rank order, call
`execution.profiler_ranks(worker_nodes)` to list the ranks to download.
Only selected workers launch collectors. Their host and disk reservations
are separate from the training spill budget. Enabling profiling leaves
Runtime trace coverage and spill sizing unchanged. The node needs enough
free RAM for both training and the selected collectors.

For split training, capture starts before the first contributing `forward_backward` and
ends after the final selected `optim_step`. It includes all executor calls and
any evaluation between those boundaries. An interrupted window ends capture for
that run. Each selected rank records device metrics on its assigned GPU by default.
Counters require support and permission on that GPU. `gpu_metrics_frequency`
selects the sampling rate, and `gpu_metrics=False` disables the native counters.
NVTX ranges identify updates, individual tasks, input staging, and time workers
spend waiting for the next command or for all ranks to be released.

If native NVLink counters are missing, opt in with
`Execution(profiler={"nvml_nvlink": True, "ranks": [0]})`. A CPU thread
samples the selected GPU during the capture window and adds
`NVML NVLink TX (GB/s)` and `NVML NVLink RX (GB/s)` to the Nsight timeline.
These rates cover payload traffic across all links on the device, including
traffic from other processes. Each sample represents the preceding interval,
typically about 1 ms. This sampler runs independently of `gpu_metrics` and
its frequency. It defaults to off and adds CPU overhead when enabled.
An unavailable NVML counter or missing sampler library produces a worker
warning and leaves the rest of the capture active.

The activity-buffer flush interval defaults to 60 seconds. Short captures can
keep activity records until collection ends, reducing pauses in kernel
submission. Longer intervals can use more profiler memory. Pass
`Execution(profiler={"start_step": 3, "num_steps": 1, "cuda_flush_interval_ms": 10000})`
at run creation for a 10-second interval. On supported workers, `0` flushes
buffers as they fill.
A new workload defaults to capture off. When replaying saved plans, omitting
`execution` inherits their settings. An explicit `execution` with `profiler=None`
disables capture for that run. Keep the other execution settings from the plan.

`capture = training.profiler_capture(rank=0).result()` reads bounded per-rank metadata.
`capture.record.status` is `pending`, `ready`, `failed` or `missing`; its `window`
records selected/completed updates, history and first/last request IDs. Native
reports finalize after worker exit, so a completed selected update can still have
pending report status. After `training.close().result()`, query until finalization
finishes. A ready report requires both complete worker evidence and successful
collector exit. Download a ready report with
`capture.report.download("traces/nsys/rank-0.nsys-rep").result()`. The client
creates parent directories and verifies the downloaded bytes. Choose a destination
with room for one report per captured rank. Failed captures may retain a partial
report, identified by their status and error. Capture publication failure does
not repeat completed training.

After reconnecting with the same session, use
`service.get_profiler_capture(run_id, rank=0).result()`. Final manifests and reports survive
worker close and service restart. A terminal run with only a pending record is
reported as missing finalization. These reads need no writer or live worker.
The deployment installs Nsight and provides collector host, disk and finalization
allowances through `ServerLimits.creation.profiler`; client settings contain no
server paths or executable names. Captured timings include profiler overhead.

Size `disk_bytes` for the peak temporary storage of one collector. Nsight
can write several GiB of scratch while flushing a much smaller final report.
At launch, each selected worker's node checks free space on the scratch
filesystem against that allowance. Other processes can still consume space
during capture.

The [regression walkthrough](training-workflow.md) uses NumPy batches to show
whole updates, gradient accumulation and checkpoint resume. For a runnable
example with a token corpus, see [Llama checkpoint continuation](../../../examples/advanced/checkpoint_resume.py).
