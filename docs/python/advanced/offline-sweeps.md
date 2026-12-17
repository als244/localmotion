# Compare memory and bandwidth offline

One measurement run can support several allocations. Copy `measurements.lm` to
a machine with the [CPU planner](../../install.md#cpu-planner-and-service).
The workload package is needed to expand measured microbatches into a full
update or export executable Plans. You can compare budgets without a GPU,
checkpoint, training service or previous Plan.

## Plot performance against device memory

Use {py:func}`localmotion.write_memory_report` for the interactive **Memory**
chart linked from the benchmarks. This example compares a fixed global batch
across five device budgets. All memory budgets are GiB per rank.

```python
from localmotion import write_memory_report
from localmotion_client import BatchConfig

result = write_memory_report(
    "measurements.lm",
    "memory.html",
    global_batch=BatchConfig(limits={"token_capacity": 2_097_152}),
    device_gib=[8, 10, 16, 24, 32],
    spill_gib=96,
    plans="plans.lm",
)
print(result.path)
for budget, seconds in result.seconds.items():
    print(budget, seconds, result.plans[budget].name if seconds is not None else "No plan")
```

Omit `plans` to write just the chart. If the export already specifies the
global batch, omit `global_batch` too. The default host budget comes from the
measurements when it is common to all ranks. For example, an export with
both settings recorded only needs
`write_memory_report("measurements.lm", device_gib=[12, 16, 24])`.

Each point compares the measured builds, parallel layouts and traversal
orders that fill the update. The chart supports a single text training step
with equivalent rank schedules in each layout. **Winner** shows the fastest
schedule found at each budget. **Compare builds** and **Compare schedules**
show the other choices when available. Throughput, idle and recompute are
planner predictions. A missing point means the bounded search found no
schedule at that budget. Set `refine_gib=0.5` to add samples below the
first fit.

### Run a selected budget

With `plans="plans.lm"`, the planner validates and saves the winning
schedules in one executable archive. Each entry in `result.plans` is a
{py:class}`localmotion.SavedPlan`. On a compatible training allocation, pass
the selected name and the archive to a connected `ServiceClient`.

```python
chosen = result.plans[24]  # Select a feasible point from the chart.
training = service.create_training_client(
    plans="plans.lm", plan_name=chosen.name
).result()
```

If planning and execution happen in separate processes, copy `plans.lm` to
the execution client. Use {py:func}`localmotion.load_plans` to list the names.
The service checks the selected Plan against the allocation at startup.
A chart can inspect a complete recorded update even if the workload has
since changed. Saving a new executable requires matching workload packages.
If the recorded captures no longer match the installed code, use the original
packages or repeat Build and Measure.

To verify an existing result, pass `reference_plan="previous/plans.lm"`.
The reference supplies the update and host budget. The sweep includes its
device budget and checks that Plan reproduces the winning configuration and
predicted time. Use a separate path for new Plans. To mark a budget without
requiring a match against a historical Plan, use `reference_gib` instead.

## Compare global batches

Pass one `BatchConfig` per global token count to add a **Global batch**
selector. Each batch gets its own candidate search at each GPU budget.
The recorded microbatches must be able to fill each requested update.
The selector keeps the chosen device budget when both grids include it.

```python
result = write_memory_report(
    "measurements.lm",
    "batches.html",
    global_batch=[
        BatchConfig(limits={"token_capacity": tokens})
        for tokens in (1_048_576, 2_097_152)
    ],
    device_gib=[16, 20, 24],
    spill_gib=96,
    plans="batches.lm",
)
for tokens, batch in result.batches.items():
    for gib, plan in batch.plans.items():
        print(tokens, gib, batch.seconds[gib], plan.name)
```

For a multi-batch archive, pass an explicit name such as
`result.batches[2_097_152].plans[24].name` to the service if that point fits.
Choosing by shortest step alone could change the number of tokens per update.
The [runnable Memory example](../../../examples/advanced/memory_report.py)
accepts multiple values for `--tokens-per-update`.

## Compare transfer rates and inspect timelines

Use `plan_training` for detailed per-rank timelines or alternate link rates.
This example compares three GPU budgets using both the measured link and a
named PCIe scenario. All rates are absolute GiB/s.

```python
from localmotion import load_plans, plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates, TransferRates

candidates = PlanCandidates(
    memory=[Memory(device_gib=gib, spill_gib=96) for gib in (12, 16, 24)],
    communication=[TransferRates("pcie", fetch_gib_per_second=24, evict_gib_per_second=21)],
)
plan_training(
    "measurements.lm",
    "plans.lm",
    global_batch=BatchConfig(limits={"token_capacity": 2097152, "max_sequences": 4096}),
    plan_candidates=candidates,
    report="plans.html",
)

for name, plan in load_plans("plans.lm").items():
    print(name, plan.estimated_step_seconds)
```

Open `plans.html` to compare predicted full-update times, memory and admitted
schedules. Infeasible cases include the reason. Each link scenario has its own
winner for each budget. At execution, the service automatically selects the
fastest measured winner that fits the allocation. A custom-rate plan can be
replayed by passing its name to `create_training_client`.
[Named cases and replay](planning.md#named-cases-and-transfer-rates) ·
[Runnable example](../../../examples/advanced/offline_sweep.py)
