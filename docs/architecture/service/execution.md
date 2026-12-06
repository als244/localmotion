# Assignments and recovery

The service owns one ordered training run—either directly on the devices of its
own host (`DirectNodeExecution`) or uniformly across registered node daemons
(`DaemonNodeExecution`). One run never mixes direct local devices and
registered node daemons. Both backends drive the same `LiveRun`, `WorkerGroup`,
`WorkerRequests`, `RunController`, and `bootstrap` worker entry, preserving the
single training state machine and [durable result semantics](../service-records.md).

## Select, reserve and start

1. Resolve the client's logical parallelism and `Resources` selectors against
   local devices or registered node daemons. Automatic selection prefers
   equivalent GPUs and places cooperating ranks on one host when possible.
   `worker_resources` can pin individual ranks during Measure and Execute.
   [Rank placement across nodes](../../python/advanced/build/rank-placement.md)
2. Unless the client supplied saved Plans, run the preparation phases on the
   selected devices (`build`, `measurement`, `communicate` on the assigned host or
   node daemons; `plan` on the service CPU using artifacts collected over
   `NodeExchange`). Host-copy calibration combines transfer rates per hardware
   class rather than across heterogeneous GPU/PCIe setups, and Plan-set
   selection checks each participating node's available host memory.
3. Reserve every worker's device and host capacity, and its startup files and
   logs, before launching any child. Resources without confirmed cleanup stay
   unavailable.
4. Stage the verified Plans and launch the owned worker processes. Direct
   single-node runs rendezvous through a private run-owned file; multi-node
   daemon runs rendezvous directly over TCP using rank 0's operator-supplied
   `worker_address` and an ephemeral port reserved during rank 0's `claim`.
5. Wait for every worker to report ready. A worker that exits is seen at once;
   `worker_startup_seconds` bounds one that hangs.

Checkpoints require no shared filesystem: during a multi-node `save_checkpoint`,
workers stream verified shards to the service (so checkpoints remain durable
and downloadable from one endpoint) and optionally cache shards locally in each
node daemon's `checkpoint_root` by SHA-256 for fast local restore without
re-transferring unchanged shards over the network.

Preview is advisory and makes no claims. Creation may fail if capacity has become
busy; waiting is explicit. Exact-device selection never silently remaps devices.
Changing GPU class or raising a budget requires a changed setup request.

Independent phase jobs and planning searches can run in parallel. Equivalent
homogeneous workers use the same complete selected Plan with rank-specific
shards, inputs and communicator bindings. Different targets need compatible
target-specific Plans. Collective constraints include communication within weight
fetches, gradient spills and optimizer tasks, not only explicit model operations.

Distributed training candidates share a traversal ordering. Its `depth` is the
number of complete forward/backward passes; `breadth` is the number of
microbatches visited within each pass. Every worker's Plan for a candidate uses
the same ordering. An independently fastest depth on each GPU can repeat
sharded-weight fetches a different number of times. Equal depth is only an
initial constraint: final Plans must still agree on collective participation and
issue order, since different spill decisions can introduce incompatible
communication.

Matching collective order does not require matching local schedules. Workers
may retain or recompute different intermediates and fetch or spill at different
task boundaries when those choices preserve collective participation and order.
Preparation keeps such independently admitted Plans unchanged. This applies to
both replicated and sharded storage; replicated weight fetches are local, while
sharded weight fetches can introduce collectives.

If independently selected Plans disagree, preparation tries a common logical
schedule from the searched candidates. Each worker keeps its own compiled code,
measured costs and tensor sizes. The common retention, recomputation and transfer
decisions are simulated and physically admitted on every worker; only a candidate
that fits all workers and has matching collective order can run. This requires
matching task/storage topology. Failure to find such a candidate is reported as
search exhaustion, rather than relaxing the communication or memory checks.
This fallback restricts local scheduling choices and can sacrifice some
worker-specific optimization; it does not require equal wall-clock timings,
tensor sizes, kernel implementations or physical memory offsets.

## Runtime commands

The client submits a global batch through `step()`, `forward_backward()` or
`forward()`, and optimizer controls through `optim_step()`. Packing and worker
selection happen automatically. `validate_batch()` uses the prepared layouts to
reject batches that cannot fit before submission. Batch limits bound the whole
batch across workers, and scheduled padding counts toward them.

Submitting the next `step()` before waiting on the current future lets the
client upload the next batch and the service pack it while the GPUs train.
Remote daemons can also fetch each rank's input files during that time. Once the
previous request completes, the controller stages the next call and releases
execution after every rank reports ready.

The preview reports resolved shapes, counts and capacities before preparation;
step-time predictions require measured measurements. Runtime calls receive no device
placements or Plan choices.

## Failure and recovery

Heartbeats renew a node daemon's membership lease using local monotonic clocks;
synchronized wall clocks are unnecessary. Renewals are correlated, and the node
daemon bounds an extension from its request-send time so a delayed reply cannot
grant authority indefinitely.

| Event | Required behavior |
| --- | --- |
| Individual node HTTP exchange fails | Retry while membership is valid; return receipts again without repeating commands |
| Heartbeats stop | Expire the membership and drop the node from the inventory |
| Membership lease expires | Fence the membership permanently; the node daemon releases its claims |
| Node daemon dies | A restart takes its ownership locks and reconciles its predecessor before joining again |
| A worker relay loses an HTTP response | Retry the same numbered chunk within the live assignment. Both endpoints preserve delivery order. |
| A run's worker is lost | Fail the group, stop the other workers and preserve durable completed outcomes |
| Controller restarts | Use a new incarnation; mark active runs stopped and reject old membership messages |
| Cleanup fails | Record the run's outcome, keep resources unavailable and retain owners for a cleanup retry |

A lease timeout alone never proves that a node's claims were released: the
registry keeps claimed capacity owned until a confirmed stop, a leave or a
reconciliation.

An uncertain optimizer update is never replayed. Recovery creates a fresh worker
group from a completed checkpoint. The service does not claim exactly-once
execution after a crash, automatic live failover between controllers or changes
to a running world's size.

Normal shutdown drains or cancels work, stops children, closes outstanding file
owners and only then releases resources. `stop` is idempotent within a
membership. Leaving does not release the operator's scheduler allocation.

---

Previous: [Node registration and control](nodes.md) ·
[Architecture index](../README.md) ·
Next: [Durable service records](../service-records.md)
