# Pool occupancy over a step

`python -m localmotion.diagnostics.occupancy` reads a plan the store holds and says
what occupies the spill pool and the execution pool at every moment of the
step, attributed to objects and to what those objects are for, as tables and
as pages. It runs on the machine that planned the step or on any other: the
store's files are all it needs. With the traced step's diagnostics it also
puts both pools and the transfer lanes on the device's clock.

## Inputs

A plan store keeps each planning result under
`<store>/v1/planning/results/<xx>/<key>/selection.json`, and the program it
was made for under `<store>/v1/planning/programs/<yy>/<digest>/program.json`,
where the digest is the selection's `program_digest`. A certified plan's
admitted layout is in `certificate.npz` beside its selection, and the tool
reads the two together; a selection with no certificate beside it is read as
it stands. The tool finds the program from the selection; `--program` names
one explicitly. These are low-level planner artifacts. For portable Plans, use `write_report(result, path)`.

Some entries under `results/` name a plan without carrying its evidence (no
`simulation_result`); the tool refuses those and says so.

```text
python -m localmotion.diagnostics.occupancy <selection.json>
    [--program program.json] [--step steps/12gib.json] [--tokens-per-step N --gpu-count G]
    [--unconstrained] [--all-save] [--by category|role] [--at 5.46,11.05]
    [--html DIRECTORY] [--json]
```

| argument | meaning |
|---|---|
| `selection` | The stored planning result to walk. |
| `--program` | Its program, when it is not beside it in the store. |
| `--step` | The traced step's diagnostics JSON. Adds a second view on the device's clock: the spill pool and the lanes from the traced tasks and transfers, and the execution pool with each lease placed at the device times of the events that open and close it. |
| `--unconstrained` | Also the plan's own floor, as `unconstrained.html` (below). |
| `--all-save` | Also the program at its cheapest alternatives, as `all_save.html` (below); with `--program` and no selection, only that view. |
| `--by` | Group by the tool's categories (the default) or by the program's object roles. |
| `--at` | Seconds into the step to add as columns beside the peak. |
| `--tokens-per-step`, `--gpu-count` | Global tokens and participating GPUs for the **Tokens/s/GPU** tile. Portable plans supply the worker count automatically. |
| `--html` | A directory to write the pages into: one page per view, `simulated.html` and `traced.html`, and an `index.html` that links them and carries the tables. The simulated and traced pages name their pool capacities under the title. |
| `--json` | The snapshots as JSON instead of tables. |

## What the tables say

One table per pool and view. The first column is the pool at its peak, one
column per `--at` time follows, and the last is each category's own peak and
when it happens. The header names the peak the walk found beside the peak the
planner reported for the same plan; on the simulated view the spill pool's two
are equal, because the walk applies the simulator's rules, and the execution
pool's capacity is the admitted layout's.

```text
spill pool: peak 145.31 GiB at 5.19 s (planner reported 145.31 GiB), capacity 150.00 GiB
  category                     peak          5.46 s        own peak
  saved activations     99.88 GiB  69%     99.75 GiB  69%     99.88 GiB   4.3s
  optimizer state       29.92 GiB  21%     29.92 GiB  21%     29.92 GiB   0.0s
  weights               14.96 GiB  10%     14.96 GiB  10%     14.96 GiB   0.0s
  ...
```

## Categories

Every byte is attributed to the object holding it, and from the object to a
category, from its role and the phases of the tasks that make and read it:

| category | what it is |
|---|---|
| weights | Parameters. |
| optimizer state | The optimizer's state, moments and the like. |
| model gradients | Gradient objects a task accumulates into or the optimizer reads: the gradient of a weight. |
| tangents | Gradient objects handed from one backward stage to the next. |
| saved activations | Activations the forward made, held for a later task: the next stage of the same microbatch after the walk has run the other microbatches through this one, or the backward. Whatever the value means to the model, it is what the forward saved: a weight gradient a fused forward computes early, because a loss's own gradient needs no tangent, is a saved activation until the backward makes the gradient object from it, by copying it or by taking its storage over. |
| recomputed activations | Activations a backward-phase task made, by re-running a forward. |
| inputs | Floating-point values no executing task makes: what the step was given. |
| control | Integer and boolean values: tokens, targets, sequence lengths, indices and counters, which steer kernels rather than carry the model's arithmetic. The lowering gives every non-floating value this role. |
| task workspace | A task's scratch in the execution pool, the layout's own lease. |
| buffers, outputs | The program's roles of those names: registered buffers such as rotary tables, and the step's outputs. |
| other | The program's `other` role: an object its program gives no more specific role. |

The default memory charts combine model buffers, inputs and control tensors into
**Other**. All three count toward pool totals at every timestamp. The tables and
the explicit `--by role` view show their individual contributions.

Every role a program can declare has its category, and the tool refuses an
object whose role is none of them rather than invent a category for it.
`--by role` groups by the program's roles instead: `input`, `parameter`,
`optimizer_state`, `gradient`, `activation`, `buffer`, `control`, `output` and
`other`; task workspace keeps its own name.

## The rules

**Attribution is by object, never by storage slot.** An alias group is one
storage slot, and several objects occupy it over a step: a slot that held a
saved activation during the forward can hold a tangent during the backward.
The walk names, for every byte, the object whose producing task has started
most recently, so the slot counts for whichever value is live. An object no
task produces in a slot that some task produces into is a view of that
task's output, the way a backward reads the forward's saved value under a
second object id, and is not a value of its own. Only the tasks the
selection executes count, so an output of an alternative that was not chosen
never appears.

**The spill pool follows the simulator.** A retained alias group -- checkpoint
state -- holds a spill copy for the whole step. Any other group holds one from
the moment its evict or write-back is issued until the fetch that brings it
back completes, or until it is released, and a group the schedule starts on
the host holds one from the start. Issued means the simulator's submission,
the transfer's `ready_ns`: the simulator charges the copy when it submits the
transfer, however long the copy then waits for its lane, as the runtime
reserves the copy's destination at the task boundary. On the device's clock a
transfer is issued at its trigger task's end. That is why the simulated view's
spill peak equals the planner's reported one. The walk frees a released copy
at the release's trigger task's end, even where the simulator holds the
release back: behind a write-back of the same group still on its lane, or
behind an earlier action still waiting.

**The execution pool follows the admitted layout.** Every lease occupies its
bytes from its predicted start to its predicted end: fetch destinations, task
outputs, initial objects, and task workspace as its own category. The header
shows three numbers. The walk's peak is the sum of the leases live at once.
The planner's reported peak is the simulator's: the same object bytes -- the
two agree to the byte -- plus each task's declared workspace, where the
layout leases the task's allocations one by one, aligned and held for their
lifetimes, so the walk's workspace is somewhat larger. What the layout
requires is that peak with every lease at its fixed offset, which the walk's
perfectly packed sum can only reach or undercut.

**A handed-off lease is the output's from the handoff.** A task's output
may take over the storage of one of its inputs -- a head backward adopts
the head forward's weight-shaped output as the weight gradient, say -- and
the layout records that as no lease of the output's own: the input's lease
runs on and is retired by the output's evict or release. The store keeps no
other record of it, so the walk infers it: an executing task's output
without a `task_output` lease, beside exactly one lease of an input of the
output's size that outlives the task, is that lease's next occupant, from
the task's start. Without this the gradient reads as a saved activation
until its first evict.

**On the device's clock, a lease sits at its events.** A traced step
records no leases, and the device's clock drifts from the simulator's over
a step, so the leases cannot be drawn at their predicted times against
lanes on the device's clock. Every predicted instant is an event's -- a
task's start or end, a fetch's issue at its trigger task's end, an evict's
or write-back's completion, a release at its trigger task's end, or the
step's end -- and the traced page places each lease at those events'
traced times. An instant no event names is interpolated between the task
boundaries around it, and the panel says how many were.

## The pages

`--html` writes one page per view, self-contained with the data inline, plus
an index carrying the tables. A page stacks, top to bottom, the summary, the
lanes, the execution pool and the spill pool, and every panel shares one
zoom, so a burst on the evict lane and the step in the spill pool it causes
are read against one time axis.

- **Step summary.** The measured or predicted step time, token throughput, peak GPU
  and spill memory, idle time, lane utilization, transfer volumes and effective versus
  planned rates are all visible. **Recompute** shows the share of the step
  spent repeating forward operations during backward.
- **Execution timeline.** Fetch, compute and evict share one time axis. Triangles above the Compute bar
  mark stage changes. Ticks below it mark microbatch changes
  in execution order. Bar gaps show time outside compute tasks. Hover for the stage and microbatch.
- **Transfers.** A fetch or evict spans its whole operation. When phase timings are
  available, Fetch shows H2D above all-gather. Evict shows reduce-scatter above D2H.
  Other collectives appear by their recorded operation. Hover for
  duration, payload size and bandwidth. Host-copy rates use physical bytes copied.
  Collective rates use the larger per-rank input or output payload divided by
  elapsed time, including peer waits. The whole-transfer rate uses the full
  execution object's size. Measured rates come from the device clock and planning
  rates come from simulation. Select a bar for exact timestamps and identifiers.
  Older plans can have only a combined transfer interval.
- **Execution and spill memory.** Each stacked area shows occupancy over time. A
  dashed line marks capacity and a dotted line marks the peak. Hover over a band
  to see its contribution and the total. The collective timeline and transfer
  accounting follow the two memory plots.

### How to read Recompute

A stage can keep its expensive outputs and still repeat some forward
operations. For example, a backward task can reuse a saved attention output
and regenerate its input normalization. The **Recompute** card counts the
normalization even if the stage selected `save`.

Build identifies calls that the forward and backward graphs share. After
fusion, it groups consecutive launches that perform the same kind of work.
The compute lane shows confirmed forward replay in yellow, kernels that
combine replay and gradients in orange, and unclassified work in muted
purple. Select a backward task to see the durations. Calculations internal to
a backward operator, such as reconstructing scores inside an attention
kernel, fall outside this graph-level measurement.

- **Runtime** uses timing events recorded on that rank's compute stream for
  this traced update. The percentage is the union of confirmed replay
  intervals divided by the full step duration, including idle time. Stream
  intervals can include launch gaps. Ordinary updates record no replay events.
- **Plan** estimates the same share from a separate observation of the
  compute stream during Measure. It scales the intervals to each simulated task's
  duration. The samples used to price the task run without replay events.
- **Recompute** includes only confirmed replay. Mixed and unclassified
  intervals can contain additional replay. Hover over the card or expand
  **Timing and memory details** to see both excluded shares. A dash means
  the available timings cannot establish a value. A fully classified
  backward with no replay shows **0%**.

Neither report requires a profiler. Older executables and traces lack these
boundaries. Run Build and Measure again for a new estimate and trace an
update for a new runtime measurement. **Retention policy overhead** compares
the isolated costs of the selected `recompute` options with their `save`
alternatives. That comparison can be zero while replay consumes time.

### Stage choices

In **Tasks**, the **Model stages** table follows the partitions created by
Build. A decoder block can span several stages. Gray **Forward only** cells
show the frozen prefix of a fine-tuning workload. Select one to open its
forward measurement. Green and yellow cells identify the retention option
selected for each microbatch. Small red arrows follow consecutive compute visits. At the end of
a row or pass, a return arrow runs between cells to the next visit. Choose
**Forward** or **Backward**. For four microbatches, a 1 × 4 forward traversal
moves right across each stage and wraps to the next row. A 4 × 1 traversal
moves down each microbatch and returns to the top of the next column.
**Expand stages** to see every transition inside grouped rows. Hover over a
cell for its exact visit number and destination.
In a multi-plan report, **Compare with** lists the cells whose selected options
differ for that rank, even when both plans have the same totals.

Both saved plans and runtime traces list every stage's available alternatives.
Stages that compile to the same tasks share a *kind*, lettered in the order
the step reaches them. Each kind is one
card under **Executable measurements**, titled with its letter and model location,
with how many occurrences chose each alternative. The map above the cards
shows each stage's model location, the choice in each microbatch, and its kind with the
number of stages of that kind and, when they are elsewhere too, which.
Consecutive stages with the same executable forms share a line. In each
microbatch column, a split color shows the fraction of those stages that
selected each option. Hover for the counts or use **Expand stages** to see
them individually. **Model location** uses the registered parameter owners
for that stage, such as `blocks.38.moe.shared`. A stage that only reads
buffers uses their owning modules. Hover over a location for additional
references, including shared buffers. Select a choice in the map to open its
executable measurements. A model
whose layers each compile differently has one kind per stage. A card sets a
kind's alternatives side by side, the selected one
outlined: each task by what it does, where `(accumulating)` marks a backward
that adds into gradients already there, with its measured time, the device
bytes its inputs, outputs and
mutated objects reach, its workspace, and their total, then the pair's time
and what the alternative holds between its forward and its backward.
**Isolated replay** estimates the replay in each backward alternative,
including those the plan did not select. Hover for mixed and unclassified
durations. On a runtime trace a measured column gives the traced step's median over the
occurrences that ran, with the range on hover; an alternative that was not
chosen never ran. Tasks outside every alternative follow in one table, each
named by its operation, with the parts of the model it touches.

Dragging across a span zooms to it, shift-dragging pans, scrolling zooms
around the cursor, **Fit** resets, and the buttons zoom in steps. A lane is rasterised by pixel column: a column is
filled when any bar covers part of it and takes the colour of the category
covering most of it, so a burst of transfers far narrower than a pixel is a
visible block rather than a hairline at any zoom.

## The floors

A floor is the step with nothing to plan around: every task back to back at
its measured time, every object resident from its production, or from the
step's start for checkpoint state, to its last use, and each task's
measured workspace while it runs. Nothing spills, the lanes are empty, and
the execution pool's peak is what the step would need to run this way: the
contrast a budgeted plan's page is read against. Two floors differ in
whose alternatives they are taken at.

- **`--unconstrained`**, the plan's own: its alternatives as the plan fixed
  them, recomputation included, so the compute is what that plan does.
- **`--all-save`**, the program's: every alternative at its cheapest option
  by the measurements, which for a save-or-recompute choice is `save`. This is
  the compute floor the planner reports as the unconstrained step and the
  figures draw as the ceiling.

## From Python

For animated views of these saved simulated timelines, including transfer
backlog and physical placement construction, see the source-tree
[plan video tools](../../../tools/pressurefit_trace/video/plan/README.md). They reuse this
module's role attribution and interval accounting and accept the annotated
plans written by the collection workflow.

`localmotion.diagnostics.occupancy.attribute(selection, program, *, diagnostics=None)`
takes the three files' contents as mappings (`unconstrained(program,
selections)` takes the program and a plan's choices, `all_save(program)` the
program alone); `localmotion.planning.plan_store.reader.read_stored_selection(path)`
gives a stored selection with its certificate merged in under
`admission_certificate`, which is the mapping `attribute` reads. `attribute`
returns a `PlanOccupancy` with `spill` and `execution` (`Occupancy` objects
with `at`, `peak`, `peaks_by` and `series`; `execution` is `None` without an
admitted layout), the `tasks` and `transfers` as spans, the `facts` the
attribution rests on and, on the device's clock, `interpolated_leases`, how
many lease instants no traced event named, and the step's `collectives` and
`transfer_phases`; `write_pages` and `table` take those.
