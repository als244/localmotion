# Simulation

The simulator deterministically replays an explicit `LocalMotionProgram`,
`MemorySchedule`, graph-pair selection, device configuration, and optional
physical admission. It never invokes the planner. A [search](search.md) calls
it while evaluating candidates, and the same public API can evaluate a
supplied schedule independently.

Runtime-global shared aliases retain their true sizes in the `LocalMotionProgram`,
but are projected out of the plan's movable alias set. Their execution and
retained-spill footprints are subtracted from available capacity before the C
simulation runs and added back to decoded physical peaks. They therefore
consume real budget exactly once without acquiring plan-owned actions.

## Resources and intervals

The model includes:

- ordered compute tasks on execution resources;
- independent fetch and evict **lanes** -- one serial byte-moving resource per
  route. A simulated lane stands for the runtime's queue and
  [lane](lanes.md) taken together: copies on one route are ordered and do not
  overlap each other, and the two routes can overlap. Their payload rates
  depend on whether the reverse lane is also moving bytes. A simulated lane is
  not the runtime's lane *contract*, which the simulator has no model of and
  does not need -- what it prices is occupancy, not transport. A copy that is
  eligible while the lane carries another records a `lane-busy` stall, so
  queueing is told apart from the waits a plan arranges for itself;
- calibrated solo and concurrent directional bandwidth;
- object residency and task input readiness;
- physical allocation deltas and reuse dependencies.

Each `TaskInterval` records ready, start, and end time, and what it waited
for. Each `TransferInterval` records the action and boundary that triggered
it, its direction, queue and wire timing, and bytes. `SimulationResult`
carries the makespan, the task and transfer intervals, per-device and spill
peaks, and every capacity shortfall the plan waited on.

The spill peak has a transient part. A spill lease is persistent when the
initial or final residency places its alias in spill or the alias retains its
spill copy, and is held from the schedule's start to its end; any other lease
is transient. The result reports the peak of
transient spill and the transient spill still held when the schedule ends.
Shared residency is persistent. Admission of [Plans run in
sequence](physical-admission.md) charges persistent spill once and the largest
transient peak.

## Memory actions

The four action kinds of the [IR](ir.md#memory-schedule) have one simulated
meaning each, and the runtime's executor keeps the same contract:

| action | route | requires | leaves |
|---|---|---|---|
| fetch | fetch | a current spill copy and no device copy | a current device copy; the spill copy is dropped unless the alias retains it |
| write-back | evict | a current device copy with no copy of it in flight | the spill copy current; the device copy kept, allocated and authoritative |
| release | none | a current device copy, and a current spill copy when the value is still needed | the device copy dropped at once; the spill copy is dropped with it unless the alias retains it |
| evict | evict | a current device copy with no copy of it in flight | the spill copy current and the device copy dropped when the copy lands |

A write-back whose spill copy is already current completes at its trigger
without occupying the lane. A release behind a pending write-back of the
same alias waits for the copy to land, the way a fetch with nowhere to land
waits for room, and holds the actions behind it while it waits. A value is
still needed after a release when a later task reads it or the final
residency names it. A release that would drop the only current copy of a
value still needed -- its device copy, with no current spill copy beside
it -- is refused at the release, as an `invalid-release`. A release beside a
current spill copy goes ahead and, unless the alias retains that copy, drops
it as well, so a value still needed is refused where it is missed: at the
fetch that needs a spill copy, as an `invalid-fetch`; at the task that reads
it, as a `task-input-deadlock`; or at the final residency that names it, as
a `final-residency`. Schedule validation applies these rules before any
simulation, in the schedule's order of tasks and actions rather than in
time, and refuses such a schedule at the same release, fetch, task or final
residency with a `ValidationError`. A value nothing needs any more is
released freely, whatever its spill copy holds.

A device-to-spill copy carries the version it started from. A task that
writes the alias while the copy is in flight leaves the spill copy stale,
never current by fiat, so a later fetch or the final residency reports the
loss instead of the simulation hiding it.

Each `TransferInterval` names the action kind that issued it beside its
direction, so write-backs are distinguishable from evictions on the evict
lane.

## Solo and concurrent bandwidth

Each device names four positive integer rates in bytes per second: fetch solo,
fetch concurrent, evict solo, and evict concurrent. A pair of equal rates gives
the fixed-rate model. The simulator integrates remaining bytes at the applicable
rate without adding per-transfer latency. Latency remains in calibration,
configuration, and saved metadata, but neither simulation nor the planner's
transfer-duration estimates use it. This applies to every route, including
opening fetches and terminal writebacks. Queueing, source-readiness, and memory
waits still apply. Queued or source-blocked copies do not contend. Reverse lanes
on different logical devices do not affect each other.

An alias group with transfer phases moves through them in order: a copy phase
moves its bytes at these rates, and a timed phase occupies its named serial
resource for its recorded duration, whatever the rates. Readiness is published
once every phase has completed.

For example, a 100-byte fetch starts at 2 bytes/ns. An evict starts 25 ns later,
when 50 fetch bytes remain. If the concurrent fetch rate is 1 byte/ns and the
evict stays active, fetch finishes at 75 ns. If the evict finishes earlier,
the remaining fetch bytes immediately return to the solo rate. Both directions
are updated at starts and completions; overlap is a result of
the simulation, not an average fraction supplied by the caller.

The C implementation preserves billionths of a byte across rate changes and
rounds only completion times up to integer nanoseconds. Overflow-safe integer
arithmetic keeps replay deterministic. The independent Python oracle uses
unbounded integers and updates progress at every event.

Runtime calibration measures both rates for pinned host, network, and SSD
routes. `CommunicationInfo` keeps both, and planning carries all four into the
simulation configuration a Plan saves; distributed calibration takes each
rate's minimum across ranks. Without a reverse calibration, the concurrent
input equals the measured solo rate. The copy-rate
model does not infer compute interference, cross-device contention, or SSD
cache-state prediction. Search heuristics use the faster rate as a lower bound until a
concrete schedule can be scored with the event simulation.

## Measured compute and collective interference

Programs may additionally supply task resource phases and paired overlap costs.
A task phase either computes or occupies a named queue, such as a communicator.
An optimizer therefore reserves that queue only during its measured collective
segments. Those segments share submission order with transfer collectives;
waiting for the queue retains task memory but consumes no compute work.

A paired observation gives progress rates for compute and communication.
While they overlap for `dt`, each completes `rate * dt` of its isolated work.
Each resumes its solo rate when the other finishes. This applies to a timed
transfer phase and to a standalone communication task such as a gradient
reduce-scatter. Queued time, allocation sizes, and copy bandwidth are unchanged.
The simulator uses the minimum applicable pair rate with several active peers.

### How Measure obtains the rates

`measure_communication` times groups together when they partition the workers
and agree on operation, group size, dtype, buffer layout, and payload size.
For instance, two storage groups with ranks (0, 2) and (1, 3) run concurrently.
Each group's observation retains its own participants and shard order.
Incomplete or ambiguous partitions are measured individually. A symmetric
schedule uses the slowest group duration in the family.

The preparation service calls `measure_overlap` after isolated measurements.
It runs the compiled task alone, the framework collective alone, then both
together. A provider such as an expert exchange runs inside the original task
with its own process groups. Its isolated time already includes that work.
The paired sample estimates the additional interference with external
communication. A start gate lets workers submit both streams before GPU timing
begins. The probe checks actual overlap using NCCL events, excludes the first
collective and unfinished tails from the transfer estimate, and discards the
pair if a gate times out on any worker.

The transfer reference in a probe is a burst of back-to-back collectives.
For a standalone collective, Plan already has a separate measurement of one
call, including startup latency. It adds the largest nonnegative increase
in transfer time across supported ranks to that isolated time. Each rank's
increase is the median paired interior time minus the median burst reference.
For an isolated duration `t` and increase `d`, transfer progress while
overlapping is `t / (t + d)`. This avoids multiplying startup latency by
the slowdown of a much shorter steady-state transfer. Compute progress,
compound transfers and explicit rates without matching trial evidence
keep their original calibration.

Automatic probes bound the added work for provider programs and standalone
collectives. They prioritize repeated expensive forms in each direction and
message sizes that contribute the most collective time. The evidence records
selected pairs, skipped forms, unsupported observations and per-rank times.
Cache hits reuse only supported evidence agreed upon by all workers.
Specifying stages or a trial count requests broader coverage.

With missing evidence the simulator uses isolated timing. Examples include
tasks with their own observed framework collectives, workers with different
probe sequences and messages that do not fit alongside the task. Separate
communicators have distinct timing classes. The default sharded schedule
still models one ordered collective queue per device. It does not predict
concurrency between different communicator streams, arrivals on different
ranks, host submission delays or arbitrary multiway interference. See the
[program reference](../reference/internals/ir.rst) and
[C tables](../c/simulator.md#task-phases-and-measured-overlap) for the contract.

## Trigger-time capacity

Transfer capacity is charged at the directive trigger, not when the copy
reaches the wire. This matches runtime behavior: `after_task()` reserves the
destination before returning, while the worker may submit the transfer later
after earlier lane work completes.

A reservation with nowhere to land does not fail the simulation. It waits for
room and is retried, exactly as the runtime does, so a plan that comes up short
is slower rather than rejected. The wait appears as a `device-capacity` stall
and the shortfall as a `CapacityViolation` beside it: the stall says when and
for how long, the violation says by how much.

The simulator receives `ActionPhysicalDelta` values for these reservations and
`TaskPhysicalDelta` values for task allocations/releases. It also consumes
`MemoryReuseDependency` edges emitted by physical admission. A successor that
reuses an evicted range cannot start before that eviction completes, even when
the nominal object schedule would otherwise permit it.

## The production path

`simulate()` always uses the installed C simulator and fails closed if the
library or ABI is unavailable. The readable Python implementation is a
non-installed differential oracle under `qualification/reference/python/simulator`; it is
never selected by production configuration or a diagnostic flag.

## Fidelity

Plan measurements predict task compute spans; transfer calibration predicts copy
duration; the scheduler predicts readiness and lane overlap. Runtime tracing
can compare, execution by execution and transfer by transfer:

- simulated and real start time;
- simulated and real duration;
- measured and real task-event duration;
- simulated and real inter-task gaps;
- simulated and real selected-task span.

Simulator fidelity is evaluated on warmed execution. Startup fetches and final
cooldown are reported separately so their transfer and readiness costs remain
visible rather than being folded into selected-task timing. [Step
boundaries](step-boundaries.md) defines that cycle — which synchronization
points separate repeated invocations, and which of the boundary costs the
makespan does and does not price.

The [execution diagnostics guide](../python/advanced/step-diagnostics.md) defines the
real-versus-simulated task and transfer fields, clock domains, selected-span
summary, trace-integrity checks, and investigation workflow.

---

Previous: [PressureFit](pressurefit.md) ·
[Architecture index](README.md) ·
Next: [Physical admission and offset handling](physical-admission.md)
