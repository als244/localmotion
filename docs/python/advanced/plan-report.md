# Interpreting a Plan

## Compare planning candidates

Write `plans.html` with `plan_training(global_batch=batch, report="plans.html")`. Open **Compare
plans** for a table of full-update times and feasible schedules. The table
groups rows by communication assumptions and memory budget. Filters appear for
the settings that vary, including parallelism, stage policies, microbatch
size, recomputation, passes × breadth and optimizer order. Selecting a row
opens its timeline. Use its plan name for explicit execution if that schedule
was saved in `plans.lm`. [Plan candidates and replay](planning.md)

## From the training client

```python
# No step has run yet.
report = training.plans.report().result()
report.download("plans.html").result()
```

The standalone HTML includes prepared build configurations, retained candidates
with estimated call durations, rejected candidates with reasons, and links to
each worker's detailed memory and lane report. Gradient accumulation paths are
separate views. Choose a worker Plan, then zoom or pan all its panels together.
Fixed runtime/reserved GPU memory is listed separately from execution-pool usage.
**Tokens/s/GPU** divides global tokens by the selected view's step time and the
number of participating GPUs. The prediction uses scheduled tokens. The runtime
trace uses the actual submitted tokens.

Expand **Parameter summary** in `plans.html` or `runtime.html` for the
workload's trainable and frozen tensors, their shapes and dtypes, model compute
precision, and optimizer settings. Build saves the same logical inventory as
`localmotion.parameter_summary(workload)`. Every rank and accumulation view
uses the full-model counts. Older Builds can still produce reports with the
metadata they recorded. [Parameter inventories](build/trainable-parameters.md)

The **Fetch** and **Evict** lanes use the same category colors as the execution
and spill memory plots. All three group inputs, buffers and controls under
**Other**. Each vertical mark identifies the start of a copy.
Zoom into a dense run of short ticks to see individual transfers. A collective
inside a transfer has a stripe in the object's color. Wide copy bars show the
tensor name directly. Hover for its name, original category, storage alias and
timing, or select the bar to keep those details open. Registered weights, tied
names, gradients and optimizer state use their Build names.
Intermediate tensors show the producing task and its location in the model.
The location uses the same module owners as **Tasks**. A stage that reads a
shared buffer such as a rotary embedding table shows the block that owns its
parameters. Stages with only buffers show the buffer owners.

Open **Timing and memory details** to see fetch and eviction bandwidth, both
when a direction runs alone and when the two run together. Measured collectives
show the largest timed payload for each operation and group size. **Scale-up**
means ranks share a node. **Scale-out** means each participant is on a different
node. Groups spanning nodes with local peers are labeled **Scale-up + scale-out**.
The effective rate is the larger per-rank input or output divided by collective
time. A range covers multiple observations at the same size. Supplied link rates
appear separately under **Planner link rates**.

In a runtime trace, expand **Transfer accounting** below the memory pools for
individual collective events, copy and collective byte counts, and busy times.

`training.plans.summary(page=0).result()` returns a small metadata page; follow
`next_page` until it is `None` to inspect the entire family programmatically.
Neither call loads executable Plans on the laptop or runs training. After saving
a name with `training.plans.save(name="baseline").result()`, a reconnected client
can use `service.get_plans(run_id, name="baseline").result().report().result()`.

Report generation reserves up to 64 MiB by default. Pass `max_bytes=...` to
`report()` for a different limit. An exceeded limit fails without publishing a
partial report. Downloads create new files; use a new filename for each report.

## Direct engine usage

`plan_program` returns a `Plan`. Load it with `Plan.load(path)` to inspect it on
CPU; use `write_report(plan, directory)` for simulated timelines and tables. Open
its `timeline.html` for the interactive lane and memory breakdowns.
The archive includes its Program and applied measurements. It requires no source
artifact folders or live model for inspection.

## Structure

| Field | Purpose |
| --- | --- |
| `program` | Task definitions, objects, alternatives and semantic source metadata |
| `measured_program` | Applied task durations and memory evidence |
| `memory_budgets` | Total GPU allowance and spill capacity per worker |
| `pool_memory` | The measured pool-process footprint planning charged, when supplied |
| `communication_info` | Topology, supplied rates and measured communication evidence |
| `schedule`, `selections` | Selected task alternatives and transfer actions |
| `timeline` | Simulated tasks, transfers, makespan and memory peaks |
| `memory_layout` | Certified physical allocation layout, when available |
| `diagnostics` | Search evidence, candidates and counters |
| `summary` | Concise timing, memory and traffic totals |

```python
from localmotion import Plan, write_report

plan = Plan.load("training.lm")
print(plan.summary)
print(plan.simulation_only_reasons)
write_report(plan, "reports/training")
```

## Transfer assumptions and budgets

`summary["duration_seconds"]` is the simulated makespan.
`execution_peak_bytes` includes fixed device memory; `spill_peak_bytes` describes
spill occupancy. `fixed_device_bytes` is that fixed memory, compute/provider
overhead plus communication resources and reserves, of which
`communication_fixed_bytes` is the communication part. `fetch_bytes` and
`evict_bytes` include host traffic and collective payloads, which also appear
separately as `*_host_bytes` and `*_collective_bytes`. `simulation_only` says
whether `simulation_only_reasons` is non-empty, and `logical_ranks` is the
Program's world size, 1 without parallelism. Inspect `communication_info`
before comparing predictions made for different backends or machines.

A Plan with estimated memory remains simulation-only. `simulation_only_reasons`
also identifies missing executable code, allocation evidence or communication
qualification. An aggregate workspace peak cannot certify allocation lifetimes.

## Unique stages and graph pairs

The **Tasks** tab shows the model modules in each Build partition. A single
decoder block can have separate stages for its attention and experts. With
only the last blocks trainable, the frozen prefix appears as forward-only
stages and the trainable tail shows its save or recompute choices.

`program.tasks` carries the built task alternatives, including save/recompute
forms. `measured_program.task_measurements` holds their applied timing and workspace
records. Task compatibility identities allow reuse across stage occurrences;
semantic names and source metadata connect those identities to model modules.
Planning chooses among the built alternatives; it does not compile or measure.

## Search diagnostics

`diagnostics` is a `PlanningDiagnostics` tree. It records the candidates visited,
search counters, resolution outcomes and failures. PressureFit may also produce
[cut traces](pressurefit-trace.md) for stepwise replay of its decisions.
The [field reference](plan-report-fields.md) describes these search records.

A feasible result and an exhausted search are different: failure diagnostics
say whether a constraint was violated or the search stopped without an answer.
A sweep retains each case's Plan or failure and a best-per-budget lookup.

## Physical-layout diagnostics

`memory_layout` records fixed offsets, charged extents, lifetimes and the replay
certificate. Its identity must match the costed program, selected schedule and
admission evidence. Executor validates these again before execution.

Logical simulated peaks alone do not establish a physical layout. Fragmentation,
alignment, overlapping lifetimes, outputs and provider scratch all matter. See
[physical admission](../../architecture/physical-admission.md).

## Execution comparison

`executor.run(..., runtime_trace=True)` returns a result handle whose
`diagnostics` exposes measured tasks and transfers. Compare those records with
`timeline`; [the worked example](../../examples/diagnostics.md) shows the join.
Keep simulated prediction, measured device intervals and host dispatch time
separate. Diagnostic collection is opt-in and can add measured overhead.
