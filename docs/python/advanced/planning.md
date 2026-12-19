# Advanced Plan

Plan compares complete updates for the same global batch. It reads the
compiled programs, timings, memory evidence and measured transfer rates in
`measurements.lm`. Change the global batch, budgets, communication assumptions, scheduling or
recomputation on CPU. A new model, rank layout or computation policy needs
a new build and measure.

## Reuse measurements for a different global batch

For packed text, set `global_batch=BatchConfig(limits={"token_capacity": 1048576})` to plan a 1,048,576-token update. On eight independent input partitions, a measured 65,536-token microbatch runs twice per rank. At 2,097,152 tokens it runs four times. Ranks that share an input partition count its tokens once. Choose a token target that a measured microbatch can fill in whole rounds across the input partitions. Save each plan to its own path to keep both.

Omitted per-sequence bounds come from Build. For each full-update shape, Plan counts the available sequence slots across its microbatches and input partitions. The smallest of those counts is the default update-wide bound. Supply `max_sequences` explicitly when the workload needs a different limit. Applications submit whole sequences that must fit the chosen layout. Older measurements retain their original global batch as a default and also accept an explicit new size.

## Memory and scheduling

Use independent lists when every combination is meaningful. Each memory
budget applies per worker. Within each budget, Plan compares the measured
layouts, microbatch shapes and allowed schedules. The HTML report includes
the choices and estimated full-update time.

```python
from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates

plan_training(
    "measurements.lm",
    "plans.lm",
    global_batch=BatchConfig(limits={"token_capacity": 2097152, "max_sequences": 4096}),
    plan_candidates=PlanCandidates(
        memory=[Memory(device_gib=24, spill_gib=96), Memory(device_gib=40, spill_gib=64)],
        optimizer_ordering=["stage_interleaved", "stage_delayed", "tail"],
        recompute_fractions=[0, 0.5, 1],
        tail_save_counts=[0, 2],
        data_orderings=[(1, 4), (2, 2), (4, 1)],
    ),
    report="plans.html",
    report_alternatives=["recomputation", "data_ordering"],
)
```

- **Passes × breadth.** Each pair gives the number of passes and
  microbatches per pass. The product must equal the number of microbatches
  for the candidate. Omit the list to search supported factorizations.
  Models with random operations or mutable buffers can require the original
  microbatch order. Attention with dropout disabled permits reordering.
- **Optimizer order.** A multi-rank training step defaults to `stage_delayed`.
  A separate communication stream can reduce gradients while the next
  backward stage runs. The optimizer waits for the reduced shard. This can
  hide communication and keep more gradients live at once. A single-rank step
  defaults to `stage_interleaved`, which updates a parameter as soon as its
  gradients are ready and all reads of its old value have finished.
  `tail` runs optimizer tasks after backward. Compare these orders on an
  integrated training step.
- **Recomputation.** [Graph-pair policies](build/stage-policies.md) determine the forward/backward forms available to Plan.
  PressureFit searches which form to use for each flexible group. A
  `tail_save_counts` value fixes that many eligible forward invocations at
  the end of each pass to save. Fractions from zero to one apply to the
  remaining flexible groups. Small spaces can be enumerated exhaustively.
- **Report and replay.** The default report shows the selected recomputation
  and traversal. Use `report_alternatives` to inspect other admitted schedules
  for those axes. Open **Compare plans** and select a full-update time to see
  its timeline. Filter the comparison by layout, microbatch size, or plan name.
  The table shows settings that differ across matching plans. Layouts with
  the same compute geometry expose the input or storage settings that differ.
  Open **Tasks** to compare exact save/recompute choices and follow the traversal.
  The address links directly to the selected plan, rank, view, and comparison.
  [Stage choices](occupancy.md#stage-choices)
  Set `save_alternatives=True` to include runnable alternatives
  in `plans.lm` for explicit replay.

## Named cases and transfer rates

Use `PlanCandidates(cases=[...])` to compare specific combinations. A
case's optional `base_name` names its winning plan. Other saved schedules
extend the name with their distinguishing settings.

```python
from localmotion import plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates, PlanCase, TransferRates

budget = Memory(device_gib=24, spill_gib=96)
slower_link = TransferRates(
    "pcie",
    fetch_gib_per_second=24,
    evict_gib_per_second=21,
    fetch_concurrent_gib_per_second=17,
    evict_concurrent_gib_per_second=16,
)
candidates = PlanCandidates(cases=[
    PlanCase(base_name="measured-24g", memory=budget),
    PlanCase(base_name="pcie-24g", memory=budget, communication=slower_link),
])
plan_training(
    global_batch=BatchConfig(limits={"token_capacity": 2097152}),
    plan_candidates=candidates,
    report="plans.html",
)
```

Bandwidth uses absolute GiB/s and latency uses seconds. Measure records
collective completion for each group and message size. To model a different
network, supply bandwidth and latency for each link scope the collective
crosses if the measurement lacks those rates. For example, a two-node ring with
local peers can need both `scale_up_*` and `scale_out_*`. Clearing a gradient
buffer uses its measured GPU time in every network scenario.

With independent axes, the measured communication
scenario is always included alongside the named scenarios. Explicit cases
describe exactly the comparisons requested. Each scenario is ranked on its
own terms. A plan using custom rates requires selection by name at execution.

Use [overlap rates](offline-sweeps.md#change-communication-assumptions) to
control how fast each participant progresses while work overlaps. In
addition to `PlanCase(communication=network)`, the same scenario works in
`PlanningInputs.plan(config=config, communication=network)` for a service
proposal. Keep the original export for admission checks.

### What Measure saves

A grouped `measurements.lm` holds a collection per parallel layout. Each
collection indexes candidate builds and maps logical ranks to captured
programs. Each capture includes the program, its per-task measurements,
the calibrated program with overlap observations, and separate communication
records. Task records include timing, workspace, implementation identity and
allocation evidence. Communication records include the rank topology, host
copy rates, communicator memory and collective observations by operation,
ordered ranks, tensor size, dtype and buffer layout.

Timing scenarios change predictions for the captured ranks. They preserve
the topology, physical memory requirements, code and allocation checks.
An eight-rank measurement archive alone cannot produce an executable
32-rank Plan.

## Inspect or execute a saved plan

`plan_training` validates each executable it saves. For execution on a different
installation, you can run the same CPU check before GPU allocation.
[Validation before execution](saved-plans.md#validation-before-execution)

```python
from localmotion import load_plans

plans = load_plans("plans.lm")
for name, saved in plans.items():
    print(name, saved.estimated_step_seconds, saved.settings["build"])

rank_plan = plans["pcie-24g"].for_rank(0)
print(rank_plan.selections, rank_plan.timeline.makespan_ns)
```

Each entry exposes its resolved settings, rank memory requirements and
estimated duration for a full update. `for_rank` loads the executable schedule
for the requested operation and global batch. An ordinary single-plan file
has the name `default`.

When several ranks share a schedule, the archive stores it once and lists
the ranks that use it. Use a matching or newer LocalMotion installation
to read these grouped archives. Older per-rank archives remain readable.

```python
# Select the fastest measured winner that fits this allocation.
training = service.create_training_client(plans="plans.lm").result()

# In a separate run, explicitly choose the hypothetical communication case.
training = service.create_training_client(plans="plans.lm", plan_name="pcie-24g").result()
```

The client uploads the local file automatically. An already uploaded
artifact handle is also accepted. Selection checks the requested workers and
their allocation. The chosen plan supplies its original verified executable
schedules to the workers. [Planning API](../../reference/engine/planning.rst)
· [Build candidates](build/index.md)
