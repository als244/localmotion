#ifndef LOCALMOTION_PYTORCH_ADAPTER_H
#define LOCALMOTION_PYTORCH_ADAPTER_H

#include <stddef.h>
#include <stdint.h>

#include <localmotion/backend.h>
#include <localmotion/runtime.h>

#if defined(_WIN32)
#if defined(LOCALMOTION_PYTORCH_BUILDING)
#define LOCALMOTION_PYTORCH_API __declspec(dllexport)
#else
#define LOCALMOTION_PYTORCH_API __declspec(dllimport)
#endif
#else
#define LOCALMOTION_PYTORCH_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION 1U

/* Independent calibration session using real pool kinds/lanes. Does not install
 * the allocator or bind the process-global Runtime. The session owns bounded
 * probe pools and must be destroyed before execution. Each direction returns
 * latency_ns, solo_Bps, concurrent_Bps, solo_ns and concurrent_ns. */
LOCALMOTION_PYTORCH_API LocalMotionStatus localmotion_pytorch_spill_probe_create(
    const char *backend_path, int32_t device, const char *library_path,
    uint8_t kind, void *configuration, uint64_t capacity, void **out
);
/* Split lifecycle for capacity-bound memory calibration. Open loads only the
 * backend/libraries; acquire creates both pools and their real transfer lanes.
 * The device control pool is sized independently of the spill pool. Release
 * destroys pools/lanes but keeps the backend alive for post-release snapshots
 * and another acquisition. None of these calls installs the global allocator.
 * Calls on a handle must be serialized. Snapshot counters are cumulative from
 * open, including after release. A failed acquisition leaves the handle open. */
LOCALMOTION_PYTORCH_API LocalMotionStatus localmotion_pytorch_spill_probe_open(
    const char *backend_path, int32_t device, const char *library_path, void **out
);
LOCALMOTION_PYTORCH_API LocalMotionStatus localmotion_pytorch_spill_probe_acquire(
    void *handle, uint8_t kind, void *configuration,
    uint64_t execution_capacity, uint64_t spill_capacity,
    uint8_t disable_numa_binding
);
LOCALMOTION_PYTORCH_API LocalMotionStatus localmotion_pytorch_spill_probe_snapshot(
    void *handle, LocalMotionBackendPhysicalMemory *physical,
    LocalMotionBackendStatistics *statistics
);
LOCALMOTION_PYTORCH_API void localmotion_pytorch_spill_probe_release(void *handle);
LOCALMOTION_PYTORCH_API LocalMotionStatus localmotion_pytorch_spill_probe_measure(
    void *handle, uint64_t small, uint64_t large,
    uint32_t warmup, uint32_t measured, uint64_t *values
);
LOCALMOTION_PYTORCH_API void localmotion_pytorch_spill_probe_destroy(void *handle);

/* The id range for work that is not a planned task: allocation scope ids at
   or above the measurement scope base, which the failure report decodes. */
#define LOCALMOTION_PYTORCH_MEASUREMENT_SCOPE_BASE (UINT64_C(1) << 62)

/* ------------------------------------------------------------------------
 * Vocabulary and descriptions
 *
 * What a caller fills in -- the bootstrap config -- and what the adapter
 * hands back: the physical ledger, the capabilities, statistics, and
 * the failure record. Nothing here allocates or holds state.
 */

typedef struct LocalMotionPytorchPoolConfig {
    uint32_t pool_id;
    /* A LocalMotionPoolKind value. Not range-checked: which kinds exist is
       what the loaded libraries say, and the runtime's lookup is the one
       place that judges it. */
    uint8_t kind;
    uint64_t capacity_bytes;
    /*
     * This pool's configuration, forwarded to its kind's `acquire` untouched
     * and never read here. What it points at is agreed between whoever
     * registered the kind and whoever fills this in -- which is how a pool
     * says which machine or which device it wants without this header
     * learning any such word. NULL for a kind that needs none.
     *
     * Borrowed for the bootstrap call, like everything else in this config.
     */
    void *configuration;
} LocalMotionPytorchPoolConfig;

typedef struct LocalMotionPytorchRouteConfig {
    uint32_t route_id;
    uint32_t source_pool_id;
    uint32_t destination_pool_id;
    const char *name;
} LocalMotionPytorchRouteConfig;

typedef struct LocalMotionPytorchAdapterConfig {
    uint32_t abi_version;
    int32_t device_ordinal;
    uint64_t device_budget_bytes;
    uint64_t external_headroom_bytes;
    uint32_t allocator_pool_id;
    const LocalMotionPytorchPoolConfig *pools;
    uint32_t pool_count;
    const LocalMotionPytorchRouteConfig *routes;
    uint32_t route_count;
    uint64_t worker_poll_nanoseconds;
    /* Path of the backend shared object to load: the library exporting
       localmotion_backend_create() and localmotion_backend_destroy(). */
    const char *backend_library;
    /*
     * Extension libraries to load: each exports localmotion_library_describe()
     * and offers pool kinds, lanes, or both. They are loaded in order, stay
     * open for the runtime's whole life, and are closed after it.
     *
     * Nothing of a library runs at load. A path that cannot be opened, or
     * whose descriptor does not match this build, fails bootstrap.
     */
    const char *const *libraries;
    uint32_t library_count;
    /* Reject external/whole-process memory overruns when nonzero. */
    uint8_t reject_overbudget;
    uint8_t disable_numa_binding;
    /* Absolute mature process-external footprint; excludes in-pool state.
       Zero preserves sizing from the observed cold baseline alone. */
    uint64_t external_baseline_bytes;
    /* Independent physical availability with the measured spill pool live.
       Zero selects process-budget-only sizing. */
    uint64_t physical_limit_bytes;
    /* Device-global cost not attributed to this process, reserved before
       creating the spill pool. Requires a nonzero physical_limit_bytes. */
    uint64_t unattributed_reservation_bytes;
} LocalMotionPytorchAdapterConfig;

typedef struct LocalMotionPytorchPhysicalAdmission {
    uint32_t abi_version;
    int32_t device_ordinal;
    uint64_t device_budget_bytes;
    uint64_t baseline_bytes;
    uint64_t external_headroom_bytes;
    uint32_t allocator_pool_id;
    uint32_t pool_count;
    uint64_t allocator_pool_bytes;
    uint64_t bootstrap_process_bytes;
    uint64_t device_used_bytes;
    uint64_t device_total_bytes;
    uint8_t reject_overbudget;
    /* max(baseline_bytes, config.external_baseline_bytes). The observed
       baseline remains separately visible above. */
    uint64_t reserved_baseline_bytes;
    uint64_t physical_limit_bytes;
    uint64_t unattributed_reservation_bytes;
    /* Cold free + own process, before subtracting the global reservation. */
    uint64_t available_process_bytes;
    uint64_t effective_limit_bytes;
} LocalMotionPytorchPhysicalAdmission;

/* The three contracts this build was compiled against, and the one thing
   that varies between builds: whether libtorch was found, so the storage
   operators exist. */
typedef struct LocalMotionPytorchAdapterCapabilities {
    uint32_t abi_version;
    uint32_t runtime_abi_version;
    uint32_t backend_abi_version;
    uint8_t storage_rebinding;
} LocalMotionPytorchAdapterCapabilities;

typedef struct LocalMotionPytorchAdapterStatistics {
    uint64_t allocation_callbacks;
    uint64_t zero_size_allocation_callbacks;
    uint64_t free_callbacks;
    uint64_t record_stream_callbacks;
    uint64_t pointer_lookup_failures;
    uint64_t callback_failures;
    uint64_t physical_checks;
    uint64_t peak_process_physical_bytes;
    uint64_t observed_external_high_water_bytes;
    uint64_t physical_budget_sealed;
    LocalMotionRuntimeStatistics runtime;
    /* The pool the allocator is bound to. A runtime may own several and a pool
     * carries no role of its own, so the adapter reports the one it allocates
     * from rather than leaving a caller to guess a pool id. */
    LocalMotionMemoryPoolStatistics allocator_pool;
    LocalMotionBackendStatistics backend;
} LocalMotionPytorchAdapterStatistics;

typedef struct LocalMotionPytorchAdapterFailure {
    uint32_t status;
    int32_t device_ordinal;
    uint64_t address;
    uint64_t requested_bytes;
    LocalMotionRuntimeFailure runtime;
} LocalMotionPytorchAdapterFailure;

/* ------------------------------------------------------------------------
 * Bootstrap, physical admission and close
 *
 * One runtime per process, bound before PyTorch touches the device;
 * the physical-memory ledger it is admitted against; its close.
 */

/*
 * Creates and permanently binds one process-global slab runtime on the backend
 * the config names. Call before installing the callbacks and before PyTorch
 * initializes the accelerator. The
 * connector owns the runtime/backend for process lifetime because PyTorch's
 * selected allocator cannot safely be replaced after initialization.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocator_bootstrap(
    const LocalMotionPytorchAdapterConfig *config
);

/*
 * Idempotently reject new allocator work, stop and join the runtime worker,
 * close every route and pool, and release the concrete backend. PyTorch's
 * allocator shim remains installed; subsequent nonzero allocations fail with
 * LOCALMOTION_STATUS_CLOSED instead of accessing released backend state.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocator_close(void);

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_adapter_capabilities(
    LocalMotionPytorchAdapterCapabilities *capabilities
);

/*
 * Publishes the process-global runtime this library bound, so the frontend can
 * make the neutral runtime calls that need nothing else directly rather than
 * through an entry point here that would only fetch this pointer and forward.
 * Returns LOCALMOTION_STATUS_CLOSED, and a null handle, once the runtime is
 * released.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_runtime_handle(uintptr_t *runtime_handle);

/* Copies immutable bootstrap admission and physical-accounting evidence. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_physical_admission(
    LocalMotionPytorchPhysicalAdmission *admission
);

/* Queries current per-process physical use for seal/diagnostic boundaries. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_physical_memory(LocalMotionBackendPhysicalMemory *memory);

/* Reconciles current process bytes against the sealed or provisional cap. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_check_physical_budget(void);

/*
 * Seals the physical ledger and runtime record inventories without resizing the
 * pool. External or whole-process overruns are rejected only when the bootstrap
 * configuration enables reject_overbudget; otherwise they are reported.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_seal_physical_budget(
    uint64_t required_external_headroom_bytes,
    uint64_t runtime_record_reserve
);

/* ------------------------------------------------------------------------
 * The allocator callbacks
 *
 * The three calls PyTorch's pluggable allocator makes, and the query
 * that says which allocation a pointer belongs to.
 */

/*
 * Exact callback ABI consumed by torch.cuda.memory.CUDAPluggableAllocator.
 * The C runtime never throws and latches complete first-failure diagnostics.
 * The private C++ PyTorch adapter raises a structured, task-attributed
 * exception for a failed nonzero request because CUDAPluggableAllocator does
 * not validate a null pointer before constructing a DataPtr. Built against
 * libtorch, OOM statuses raise PyTorch's typed OutOfMemoryError and contract
 * failures raise RuntimeError; without it, every failure raises
 * std::runtime_error instead.
 */
LOCALMOTION_PYTORCH_API void *localmotion_pytorch_backend_malloc(
    ptrdiff_t bytes,
    int32_t device_ordinal,
    void *stream
);

LOCALMOTION_PYTORCH_API void localmotion_pytorch_backend_free(
    void *address,
    size_t bytes,
    int32_t device_ordinal,
    void *stream
);

LOCALMOTION_PYTORCH_API void localmotion_pytorch_backend_record_stream(
    void *address,
    void *stream
);

/* Read-only exact pointer lookup used to classify measured task outputs. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocation_for_pointer(
    uint64_t address,
    LocalMotionAllocation *allocation
);

/* ------------------------------------------------------------------------
 * Objects and storage
 *
 * Validating a CPU storage view against its lease, handing an object the
 * runtime acquired to the caller, and taking it back.
 */

/* Validate one CPU-addressable pool lease before creating a CPU storage view. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_validate_object_binding(
    uint32_t pool_id,
    uint64_t object_id,
    uint64_t address,
    uint64_t size_bytes
);

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_transfer_acquired_object_to_caller(
    uintptr_t acquisition_handle,
    uint32_t object_ordinal,
    uintptr_t consumer_stream,
    uint64_t expected_address,
    uint64_t expected_generation,
    uint64_t expected_allocation_id,
    LocalMotionAllocation *allocation
);

/* Release one caller-owned allocation from the private owning DataPtr. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_release_caller_allocation(
    uint64_t allocation_id,
    uintptr_t stream
);

/* ------------------------------------------------------------------------
 * Task boundaries and allocation scopes
 *
 * The two calls every planned task runs between, the abort, and the
 * scopes measurement opens outside a task.
 */

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_before_task_handle(
    uintptr_t task_handle,
    uintptr_t compute_stream_address,
    const LocalMotionObjectBinding **bindings,
    uint32_t *binding_count
);

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_after_task_handle(
    uintptr_t task_handle,
    uintptr_t compute_stream_address
);

/* Closes a task profiler range when frontend execution raises before after_task. */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_abort_task_handle(
    uintptr_t task_handle
);

/*
 * Attribute isolated allocator measurements without opening a fake task.
 * `plan_id` is the plan these measurements are for: an id the runtime issued,
 * whose plan need not exist, since a standalone measurement creates none.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocation_scope_begin(
    uint64_t plan_id,
    uint64_t scope_id
);

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocation_scope_end(
    uint64_t scope_id,
    uintptr_t compute_stream_address
);

LOCALMOTION_PYTORCH_API void
localmotion_pytorch_allocation_scope_abort(void);

/* ------------------------------------------------------------------------
 * Failure and recovery
 *
 * What was latched, the counters around it, and the one recovery.
 */

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocator_statistics(
    LocalMotionPytorchAdapterStatistics *statistics
);

LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_allocator_failure(
    LocalMotionPytorchAdapterFailure *failure
);

/*
 * Fault-teardown helper. The frontend must first synchronize the execution
 * device. Only a latched NO_PROGRESS allocator failure can be cleared.
 */
LOCALMOTION_PYTORCH_API LocalMotionStatus
localmotion_pytorch_recover_no_progress(void);

#ifdef __cplusplus
}
#endif

#endif
