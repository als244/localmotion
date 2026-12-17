# Planner experiments

These tools measure the planner across a reproducible corpus of workloads.

- [Corpus collection](corpus/README.md) builds and measurements programs on a GPU.
- [Evaluation](evaluation/README.md) reuses that corpus to compare planner settings,
  memory budgets and transfer assumptions on CPU.
- [Device memory reports](#device-memory-reports) reproduce the Memory links in
  the benchmark table from saved preparations.
- `cases/` contains the model specifications shared with performance qualification.

Each run records source identities, configuration and measurements. Existing
corpora and result archives remain unchanged when the tools move.

For a single training preparation, the smaller public
[offline sweep API](../../docs/python/advanced/offline-sweeps.md) exports measurements
and produces comparison tables and HTML reports on a laptop.

## Device memory reports

Use [`localmotion.write_memory_report`](../../docs/python/advanced/offline-sweeps.md)
with `measurements.lm` to write an interactive chart and optionally save
executable winners. The benchmark CLI calls that same function with the
hardware grid, links to the neighboring Plan and Runtime pages, and a saved
`plans.lm` for verification. From the repository root, with the CPU planner
installed, run this example for the 32K Qwen3.5 workload.

```bash
python -m tools.planning.memory_reports runs/qwen35-35b-32k \
  docs/_extra/reports/qwen35-35b-32k/memory.html \
  --title "Qwen3.5-35B-A3B · LoRA" --gpu "RTX 5090" \
  --extra-gib 8.5 9 9.5 10.5 11
```

The tool plans on CPU. It takes the global batch, sequence length and spill
budget from the saved Plan and uses each measured build's original costs and
transfer rates. It compares complete training steps with symmetric ranks,
including the archived layout alternatives. For exports containing one
microbatch per capture, it derives the full step's accumulation count and
tries every depth and breadth that multiply to that count. Smaller client
batches are excluded. By default the original budget must reproduce the
selected configuration and predicted step time.

To refresh predictions after the planner changes, keep the Plan and Runtime
from the measured run together. Pass `--reference-gib` with that run's GPU
budget to mark it without checking the old Plan. This mode reads only
`measurements.lm`. Set `--tokens-per-update` for a microbatch export and
`--spill-gib` if the host budget differs from Measure. For example, append
`--reference-gib 24 --tokens-per-update 65536 --spill-gib 112` for the 64K
Qwen4 LoRA run. The chart distinguishes updated estimates from the original run.

Use `--gpu H100` for the 80 GiB grid or `--gpu "RTX 5090"` for 32 GiB. The
tool includes the original device budget and refines the first transition
to a feasible plan to within 0.5 GiB. Use `--extra-gib` to sample additional
budgets, for example around a change of configuration. The table and CSV list
all sampled budgets. A missing plan means the search found no schedule for
that point. Timings can increase between adjacent points because the planner
searches each budget independently.

When runs differ only in GPU budget, publish one sweep for the workload.
Pass `--also-run 24 qwen3-30b-dp8-ep8-24gib` to the 10 GiB Qwen3 command,
for example, to sample 24 GiB and link the Plan and Runtime in that sibling
directory. Repeat the flag for additional runs. Every point in the sweep
uses the same `measurements.lm`. A Plan created from a separate Measure job
can give a different prediction at the same budget.

The default **Winner** view shows the fastest plan at each budget.
**Compare builds** draws one line per layout, microbatch size and build
configuration. Each point uses that build's fastest traversal even when
you plot a metric such as idle time. **Compare schedules** separates
the depth and breadth choices when a build has multiple traversals.
Select configurations to isolate their lines. A gap means the planner
found no schedule for that configuration at that budget. **Download all
schedules** includes those gaps and every candidate, including ones that
never won. A workload with only one candidate needs no comparison view.

The chart uses the Plan timeline for idle and confirmed replay. Effective
compute subtracts both shares from 100%. It includes mixed and unclassified
work. To inspect how much of the step those intervals occupy, see the
corresponding columns in the table.
