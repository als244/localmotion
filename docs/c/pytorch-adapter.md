# PyTorch adapter C API

Include `<localmotion/pytorch_adapter.h>`. This is the one library that knows
PyTorch allocator and storage conventions. It bootstraps the process-global
neutral runtime and publishes its handle, provides the callbacks PyTorch's
pluggable allocator calls, wraps provider streams and profiler ranges at task
boundaries, validates PyTorch storage views, and runs spill-calibration probes
outside that runtime.

It deliberately does not restate the neutral runtime. Anything reachable with a
handle the neutral runtime already owns is called there directly, so this
header carries only what needs PyTorch.

## What the adapter exposes

The header is ordered the way this page is, with a section banner at each
heading below: vocabulary and descriptions; bootstrap, physical admission and
close; the allocator callbacks; objects and storage; task boundaries and
allocation scopes; failure and recovery. Every symbol is prefixed
`localmotion_pytorch_`. The headings with no banner behind them are the two on
what bootstrap loads, [Measurement](#measurement), which is here to say the adapter
exposes none, and [Independent spill
calibration](#independent-spill-calibration), whose seven calls open the header
ahead of the first banner.

## What the adapter requires of a backend

The [backend contract](backends.md) and nothing else.
`LocalMotionPytorchAdapterConfig.backend_library` names the shared object to
load; bootstrap opens it with `dlopen()`, resolves
`localmotion_backend_create()` and `localmotion_backend_destroy()`, validates
the table with `localmotion_backend_is_valid()`, and keeps it for the life of
the runtime. The adapter links no provider library and includes no provider
header; see [backends](../architecture/backends.md).

## Extension libraries

`LocalMotionPytorchAdapterConfig.libraries` and `library_count` name shared
objects supplying [pool kinds](pool-memory.md), [lanes](lanes.md), or both.
Each is opened with `dlopen()`, and one symbol is resolved:
`localmotion_library_describe()`, which returns a
`LocalMotionLibraryDescription` in the library's static storage. Its entries
are copied into the runtime config's `pool_memory` and `lanes` lists, so a kind
or a lane from a library is resolved by exactly the lookup a built-in one is.

**Nothing of a library runs at load.** The symbol is a descriptor, not a
create: a library has no way to report a failure at load, so everything that
depends on what the hardware or the network can actually do happens later, in
a pool's `acquire` or a lane's `create`, where a failure path and an unwind
exist. A path that cannot be opened, or a descriptor that does not match this
build's `LOCALMOTION_ABI_VERSION`, fails bootstrap.

**The runtime loads nothing** — it is handed a config whose lists are already
filled in, which is what keeps `liblocalmotion` linking libc alone. The
libraries stay open for the runtime's whole life and are closed after it is
destroyed, because a pool kind's `release` and a lane's `destroy` live in them
and run during that teardown.

`LocalMotionPytorchPoolConfig.configuration` is forwarded to its pool's kind
untouched and read by nothing in between. It is how a pool says which machine
or which device it wants without this header learning any such word.

## Vocabulary and descriptions

`LocalMotionPytorchAdapterConfig` is what bootstrap takes: the pools and
directed routes as `LocalMotionPytorchPoolConfig` and
`LocalMotionPytorchRouteConfig` arrays, which id and name what the runtime
will build, the device budget and the external headroom, the worker's
poll interval and the NUMA-binding switch it passes through to the runtime, and the backend library by path. The adapter
hands back `LocalMotionPytorchPhysicalAdmission` (the ledger as bootstrap
admitted it), `LocalMotionPytorchAdapterCapabilities` (the three contract
versions and whether the storage operators were built),
`LocalMotionPytorchAdapterStatistics` (the callback counters, with the
runtime's statistics, the backend's, and `allocator_pool`, the statistics of
the pool the allocator is bound to, inside) and
`LocalMotionPytorchAdapterFailure` (the first failure, with the runtime's
record inside). `LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION` versions all of it.

The bootstrap configuration also bounds the allocator pool's sizing.
`external_baseline_bytes` is the mature process-external footprint, excluding
in-pool retained state; physical admission reports `reserved_baseline_bytes`,
the larger of it and the observed `baseline_bytes`. The sizing limit is
`device_budget_bytes`; a nonzero `physical_limit_bytes` lowers it to the
smallest of the budget, the physical limit, and the device's free bytes plus
this process's own less `unattributed_reservation_bytes`, which needs a
nonzero physical limit. Physical admission reports the free-plus-own capacity
as `available_process_bytes` and the limit as `effective_limit_bytes`; the
declared budget is unchanged. Invalid physical counters are backend failures,
not out-of-memory reports. Bootstrap refuses a configuration whose
`abi_version` is not `LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION`, so the adapter
and the Python bindings are rebuilt together.

The id range for work that is not a planned task is defined here so the
failure report can decode it: allocation scope ids at or above
`LOCALMOTION_PYTORCH_MEASUREMENT_SCOPE_BASE`. The Python bindings mirror it.

## Bootstrap, physical admission and close

- `localmotion_pytorch_allocator_bootstrap()` creates and binds the
  process-owned runtime from explicit pool and directed-route registries. It
  is called before PyTorch initializes the accelerator; the Python frontend
  then installs the allocator callbacks through PyTorch's pluggable-allocator
  hook.
- `localmotion_pytorch_allocator_close()` permanently closes the installed
  runtime, joins its worker, releases its routes, pools, and backend, and
  closes the backend library. It refuses while any caller-owned allocation is
  still outstanding. The PyTorch allocator shim remains installed and
  rejects future allocations. Close is deterministic and idempotent.
  Bootstrap also registers a process-exit handler as a last resort, which
  closes the same way except that it waits for nothing and refuses nothing:
  outstanding transfers cannot complete once exit handlers run, and it reports
  on `stderr` what was still outstanding. Python callables must still be
  closed explicitly so errors and ownership violations are reported at the
  correct boundary.
- `localmotion_pytorch_adapter_capabilities()` reports the adapter contract.
- `localmotion_pytorch_runtime_handle()` publishes the neutral runtime this
  process bound. Everything reachable with that handle alone is called on the
  neutral library; what remains here needs something only this library has.
- `localmotion_pytorch_physical_memory()`,
  `localmotion_pytorch_physical_admission()`,
  `localmotion_pytorch_check_physical_budget()`, and
  `localmotion_pytorch_seal_physical_budget()` expose and seal physical limits.
  `external_headroom_bytes` is reserved before sizing the pool; zero reserves
  no additional growth margin. Pool sizing subtracts the larger of the observed
  baseline and requested external floor, plus headroom, then aligns the remaining
  bytes to the backend's minimum allocation alignment. If no aligned bytes remain,
  or the budget exceeds the device, bootstrap refuses with
  `LOCALMOTION_STATUS_OUT_OF_MEMORY` and latches
  the bytes held as `requested_bytes`, the sizing limit as `free_bytes` and the
  allocator pool as `pool_id`, from which the Python bootstrap says which it
  was. Pool sizing preserves partial physical pages, rounding only to that
  backend alignment. Driver allocation padding is observed in the physical
  ledger and consumes external headroom. The independent `reject_overbudget`
  flag controls enforcement:
  zero reports external and whole-process overruns, one rejects them. This
  applies at bootstrap, sealing, and subsequent checks. Pool bounds and device
  allocation failures remain enforced. Sealing never resizes the pool. Its second argument is
  a record reserve it passes straight through to the neutral runtime, sealing
  the event leases and the retirement records and warm-starting every pool's
  memory-lease records in one call, so no steady-state step allocates one. A
  later callable may grow any of those inventories again during plan
  adoption. A pool's metadata is a warm start rather than a sealed limit; see
  [the runtime reference](runtime.md).
- Transfer calibration is the neutral runtime's:
  `localmotion_runtime_calibrate_transfer_capabilities()` and
  `localmotion_runtime_transfer_profiles()`, called with the handle.

## The allocator callbacks

- `localmotion_pytorch_backend_malloc()`
- `localmotion_pytorch_backend_free()`
- `localmotion_pytorch_backend_record_stream()`
- `localmotion_pytorch_allocation_for_pointer()`

The first three are the symbols PyTorch's pluggable allocator is pointed at.
A nonzero allocation failure is surfaced as a typed frontend exception before
compiled code can use an invalid address. The fourth is the read-only lookup
that says which allocation a pointer belongs to.

## Objects and storage

Only the three `localmotion_pytorch_` entries below are this library's; they
are here because each wraps a provider stream or a PyTorch storage view. The
rest of the object vocabulary is the neutral runtime's, listed here for the
shape of the workflow and specified in the [Runtime API](runtime.md#object-api);
the frontend calls those with the handle from
`localmotion_pytorch_runtime_handle()`.

- `localmotion_register_object()` creates runtime objects, resident in a pool
  or as placeholders, and `localmotion_write_object()` populates them.
- `localmotion_unregister_object()` removes one.
- `localmotion_task_publish_allocation()` publishes repeated task storages
  through immutable task records.
- `localmotion_pytorch_validate_object_binding()` validates each non-owning CPU
  view of a current pool lease. Device storage acquisition is validated by its admitted task
  or object-acquisition handle before the adapter installs the returned
  address.
- `localmotion_acquire_objects_handle()` acquires the objects an admitted
  acquisition names for a consumer stream. It is the neutral runtime's: it
  takes the integer its caller names the stream by and asks the backend which
  stream that is, so no adapter entry point is needed to reach it.
  `localmotion_pytorch_transfer_acquired_object_to_caller()` and
  `localmotion_pytorch_release_caller_allocation()` hand one to the caller and
  take it back; they are the storage operators' own, and the frontend calls
  neither.
- `localmotion_object_snapshot()` returns diagnostic state.
- `localmotion_object_location_snapshot()` returns one explicit
  pool-location view without assigning execution or spill meaning to it.
- `localmotion_object_handle_acquire()` and
  `localmotion_object_handle_release()` retain and release opaque
  runtime-global object ownership across callable boundaries.
- `localmotion_object_release_generation()` releases one exact completed
  residency generation without destroying its logical object or plan
  binding.

## Task boundaries and allocation scopes

Plan admission needs nothing but handles the neutral runtime already owns, so
the frontend calls those on the neutral library, passing the runtime from
`localmotion_pytorch_runtime_handle()`:

- `localmotion_plan_bind_object()`, `localmotion_plan_admit_task()`
- `localmotion_plan_admit_fixed_layout()`,
  `localmotion_plan_seal_fixed_layout()`
- `localmotion_plan_admit_object_acquisition()`, `localmotion_plan_create()`
- `localmotion_object_handle_acquire()`
- `localmotion_plan_close()`, `localmotion_plan_destroy()`,
  `localmotion_plan_clear_tasks()`, `localmotion_plan_wait_idle()`
- `localmotion_object_handle_release()`,
  `localmotion_object_release_generation()`
- `localmotion_register_object()`, `localmotion_write_object()`,
  `localmotion_runtime_wait_idle()`, and, from the storage operators,
  `localmotion_task_publish_allocation()` and
  `localmotion_task_validate_replacement_binding()`

Plan creation receives the plan id together with explicit execution/spill pool
IDs and fetch/evict route IDs. The adapter does not infer routes from global
runtime roles.

Task calls mirror the neutral runtime:

- `localmotion_pytorch_before_task_handle()` and
  `localmotion_pytorch_after_task_handle()` are the production task boundary.
  The before boundary exposes the task-owned borrowed binding array instead
  of copying bindings into caller storage. The storage operators consume that
  view in place and return no per-task generation container to Python. Both
  boundaries derive task identity and the semantic profiler label from the
  admitted handle; no parallel task ID or mutable label table exists. The
  after boundary queues ordinary transfers and waits for submission of any
  collective transfers. A later task acquires its inputs as their fetch events
  become available.
- The allocation wait between them is an operator rather than an entry point
  here: `torch.ops.localmotion._wait_task_allocations` forwards the
  boundary's range-reuse resolution to the neutral runtime on the caller's
  current compute stream. It carries no tensor, so it is registered against
  the schema rather than against a dispatch key.
- `localmotion_pytorch_abort_task_handle()` closes the matching admitted task
  scope and its profiler range after frontend execution aborts.
- `localmotion_pytorch_allocation_scope_begin()`,
  `localmotion_pytorch_allocation_scope_end()`, and
  `localmotion_pytorch_allocation_scope_abort()` attribute allocations made
  outside any task, on the allocator pool, without creating a fake execution
  task. `begin` takes the plan the allocations are for alongside the scope id,
  and refuses an id the runtime did not issue; the plan itself need not exist,
  as in a standalone allocator measurement. A scope runs outside any task, so
  the runtime has none to read the plan from, and anything left behind would
  otherwise be attributable to nothing. See
  [plan identity](../architecture/plan-identity.md).

Fixed placement uses the plan-owned admission and sealing calls above. The
certificate and its runtime projection are described in [Physical admission
and offset handling](../architecture/physical-admission.md).

## Measurement

The adapter has none of its own. Ranges and the annotation flag are the
runtime's -- `localmotion_profiler_annotations_set()`,
`localmotion_profiler_range_begin()` and `localmotion_profiler_range_end()` in
[runtime.md](runtime.md#profiler-annotations) -- because the runtime owns the
backend the ranges go to. The adapter opens ranges on the runtime it is bound
to, like any other caller, and exports nothing for it.

Structured runtime tracing (`localmotion_trace_prepare()`,
`localmotion_trace_begin()`, `localmotion_trace_end()`,
`localmotion_trace_read()`) and allocation measurement
(`localmotion_allocation_telemetry_start()`,
`localmotion_allocation_telemetry_stop()`,
`localmotion_allocation_telemetry_read()`) are neutral runtime calls the
frontend makes directly, passing the handle from
`localmotion_pytorch_runtime_handle()`.

## Failure and recovery

`localmotion_pytorch_allocator_failure()` and
`localmotion_pytorch_allocator_statistics()` return structured state: the
first failure, which is what stopped the runtime, and the counters around it.
`localmotion_runtime_wait_idle()`, called with the handle, is the explicit
lifecycle barrier; `localmotion_plan_wait_idle()` is the plan-local
active-poll boundary used for callable recurrence and teardown, and ignores
unrelated plans. `localmotion_pytorch_recover_no_progress()` performs the one
documented recovery: its caller synchronizes the execution device first,
and only a latched NO_PROGRESS failure can be cleared.

## Independent spill calibration

`localmotion_pytorch_spill_probe_create()`,
`localmotion_pytorch_spill_probe_measure()` and
`localmotion_pytorch_spill_probe_destroy()` own a bounded runtime with the
selected spill extension and its fetch/evict lanes. They never
install or modify the adapter's global PyTorch allocator. The Python public entry
point is `measure_communication(spill=...)`; returned rates and latencies include
backend staging/completion and can be saved independently of execution pools.

Calibration also uses the split lifecycle below once before it measures: open,
acquire minimal pools, a pinned-host spill pool among them, with NUMA binding
enabled, destroy. Runtime creation is what places the process, and the
placement outlives the probe.

Capacity-bound memory observations use a split lifecycle on the same probe:

1. `localmotion_pytorch_spill_probe_open()` loads the backend and optional
   extension, without creating pools or lanes.
2. `localmotion_pytorch_spill_probe_snapshot()` returns the backend's physical
   memory observation and cumulative backend counters. It works before
   acquisition, while the pools exist, and after release. A failed physical
   query returns an error; zeroed output is not evidence of zero memory use.
3. `localmotion_pytorch_spill_probe_acquire()` takes separate execution and
   spill capacities, the pool kind/configuration, and the NUMA-binding choice.
   A small execution control pool can therefore accompany a full-capacity
   spill pool. Both real transfer lanes are created, including their staging
   resources. An acquisition failure unwinds the runtime and leaves the probe
   open for observation or another attempt.
4. `localmotion_pytorch_spill_probe_measure()` can exercise the routes to expose
   lazy resources. Bounded warmup copies do not replace production transfer
   calibration.
5. `localmotion_pytorch_spill_probe_release()` destroys pools and lanes while
   retaining the backend for post-release observations. It is idempotent.
   `localmotion_pytorch_spill_probe_destroy()` also releases any live runtime
   before unloading libraries and closing the handle.

Serialize calls on each handle, and destroy it before starting execution.
Configuration storage must remain valid through acquisition.
`localmotion_pytorch_spill_probe_create()` sizes both pools to one capacity.
None of these calls binds the global allocator.

The internal Python `measurement.pool_probe.PoolProbe` exposes this lifecycle
and refuses persistent SSD images. Use disposable configurations for probes;
the C layer forwards configuration unchanged and cannot decide whether a
backend resource is safe to create. Raw observations are not a saved physical
admission certificate: configuration identity, deployment scope, uncertainty,
interference and transient peaks still need to be resolved by a higher layer.
No planner budget or default headroom changes when a probe is run.
