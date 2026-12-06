/*
 * Drives the PyTorch adapter's C entry points against the mock backend,
 * loaded by path the way the frontend loads a provider.
 *
 * No accelerator and no libtorch are involved: the storage operators, the
 * C++ exception path and the message it carries are the Python canaries' to
 * cover. What this certifies is everything else -- every call the adapter
 * refactor moves, in the order a process makes them -- so a split that
 * changes behaviour fails here, on a CPU, before any device sees it.
 *
 * Every stream handle passed is 0: the backend's default stream, the one
 * stream a caller with no streams of its own can name.
 */
#include <localmotion/pytorch_adapter.h>
#include <localmotion/runtime.h>

#include "runtime_test.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIB(count) ((uint64_t)(count) << 20U)
#define DEVICE_BUDGET_BYTES MIB(64)
#define EXTERNAL_HEADROOM_BYTES MIB(4)
#define DEFAULT_STREAM ((void *)0)

#define REQUIRE(condition, message)                                          \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "pytorch adapter canary: %s\n", message);         \
            return -1;                                                         \
        }                                                                      \
    } while (0)

enum {
    DEVICE_POOL = 0,
    SPILL_POOL = 1,
    FETCH_ROUTE = 0,
    EVICT_ROUTE = 1,
    OBJECT_ID = 7,
};

/* Nothing is bound yet, and every call says so the same way. */
static int before_bootstrap(void) {
    uintptr_t handle = 1U;
    LocalMotionPytorchAdapterStatistics statistics = {0};
    REQUIRE(
        localmotion_pytorch_runtime_handle(&handle) ==
                LOCALMOTION_STATUS_CLOSED &&
            handle == 0U,
        "runtime_handle before bootstrap must say CLOSED"
    );
    REQUIRE(
        localmotion_pytorch_allocator_statistics(&statistics) ==
            LOCALMOTION_STATUS_CLOSED,
        "statistics before bootstrap must say CLOSED"
    );
    REQUIRE(
        localmotion_pytorch_allocator_close() == LOCALMOTION_STATUS_CLOSED,
        "close before bootstrap must say CLOSED"
    );
    return 0;
}

/*
 * The extension library the bootstrap below loads, named by the test's
 * environment wherever the network extension is built. It registers a pool
 * kind this topology never uses, which is the point: what is certified there
 * is the loader, not the kind. A build without verbs has no such library, and
 * the bootstrap then takes none, as it does on such a machine.
 */
static const char *network_library(void) {
    const char *configured = getenv("LOCALMOTION_NETWORK_LIBRARY");
    return configured != NULL && configured[0] != '\0' ? configured : NULL;
}

static int bootstrap(const char *backend_library) {
    const LocalMotionPytorchPoolConfig pools[2] = {
        {.pool_id = DEVICE_POOL, .kind = LOCALMOTION_POOL_DEVICE},
        {
            .pool_id = SPILL_POOL,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = MIB(16),
        },
    };
    const LocalMotionPytorchRouteConfig routes[2] = {
        {
            .route_id = FETCH_ROUTE,
            .source_pool_id = SPILL_POOL,
            .destination_pool_id = DEVICE_POOL,
            .name = "fetch",
        },
        {
            .route_id = EVICT_ROUTE,
            .source_pool_id = DEVICE_POOL,
            .destination_pool_id = SPILL_POOL,
            .name = "evict",
        },
    };
    LocalMotionPytorchAdapterConfig config = {
        .abi_version = 0U,
        .device_ordinal = 0,
        .device_budget_bytes = DEVICE_BUDGET_BYTES,
        .external_headroom_bytes = EXTERNAL_HEADROOM_BYTES,
        .reject_overbudget = 1U,
        .allocator_pool_id = DEVICE_POOL,
        .pools = pools,
        .pool_count = 2U,
        .routes = routes,
        .route_count = 2U,
        .worker_poll_nanoseconds = 100000U,
        .backend_library = backend_library,
    };
    REQUIRE(
        localmotion_pytorch_allocator_bootstrap(&config) ==
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
        "a wrong contract version must be refused"
    );
    config.abi_version = LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION;

    /* An extension library that cannot be opened fails bootstrap and leaves
       nothing loaded -- which the successful bootstrap immediately after is
       what proves, since a half-bootstrapped adapter would refuse it. */
    const char *const missing[1] = {"/nonexistent/liblocalmotion_absent.so"};
    config.libraries = missing;
    config.library_count = 1U;
    REQUIRE(
        localmotion_pytorch_allocator_bootstrap(&config) ==
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
        "a library that cannot be opened must fail bootstrap"
    );

    /* A real one, where the build has one. Nothing of it runs here: its
       descriptor is read, its entries are copied into the runtime config,
       and the library stays open until after the runtime is destroyed. */
    const char *const extension = network_library();
    const char *const libraries[1] = {extension};
    config.libraries = extension != NULL ? libraries : NULL;
    config.library_count = extension != NULL ? 1U : 0U;
    REQUIRE(
        localmotion_pytorch_allocator_bootstrap(&config) ==
            LOCALMOTION_STATUS_OK,
        "bootstrap failed"
    );
    REQUIRE(
        localmotion_pytorch_allocator_bootstrap(&config) ==
            LOCALMOTION_STATUS_INVALID_STATE,
        "a second bootstrap must be refused"
    );
    LocalMotionPytorchAdapterCapabilities capabilities = {0};
    REQUIRE(
        localmotion_pytorch_adapter_capabilities(&capabilities) ==
                LOCALMOTION_STATUS_OK &&
            capabilities.abi_version ==
                LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION &&
            capabilities.runtime_abi_version == LOCALMOTION_ABI_VERSION &&
            capabilities.backend_abi_version ==
                LOCALMOTION_BACKEND_ABI_VERSION,
        "capabilities do not name the three contracts"
    );
    return 0;
}

/* The physical-memory ledger: opened by bootstrap, checked, then sealed. */
static int ledger(void) {
    LocalMotionPytorchPhysicalAdmission admission = {0};
    REQUIRE(
        localmotion_pytorch_physical_admission(&admission) ==
            LOCALMOTION_STATUS_OK,
        "physical admission is unreadable"
    );
    REQUIRE(
        admission.device_budget_bytes == DEVICE_BUDGET_BYTES &&
            admission.external_headroom_bytes == EXTERNAL_HEADROOM_BYTES &&
            admission.allocator_pool_bytes ==
                DEVICE_BUDGET_BYTES - EXTERNAL_HEADROOM_BYTES &&
            admission.pool_count == 2U &&
            admission.allocator_pool_id == DEVICE_POOL &&
            admission.device_total_bytes == (UINT64_C(1) << 40U),
        "physical admission does not describe the bootstrap"
    );
    LocalMotionBackendPhysicalMemory memory = {0};
    REQUIRE(
        localmotion_pytorch_physical_memory(&memory) ==
                LOCALMOTION_STATUS_OK &&
            memory.device_total_bytes == admission.device_total_bytes,
        "physical memory is unreadable"
    );
    REQUIRE(
        localmotion_pytorch_check_physical_budget() == LOCALMOTION_STATUS_OK,
        "the budget check failed with nothing in use"
    );
    REQUIRE(
        localmotion_pytorch_seal_physical_budget(
            EXTERNAL_HEADROOM_BYTES, 8U
        ) == LOCALMOTION_STATUS_OK,
        "sealing within the reserved headroom failed"
    );
    LocalMotionPytorchAdapterStatistics statistics = {0};
    REQUIRE(
        localmotion_pytorch_allocator_statistics(&statistics) ==
                LOCALMOTION_STATUS_OK &&
            statistics.physical_budget_sealed == 1U &&
            statistics.physical_checks == 3U,
        "the ledger did not count bootstrap, the check and the seal"
    );
    return 0;
}

/* Measurement is the runtime's, and best-effort: the mock supplies no profiler,
   so turning annotations on succeeds and every range stays empty. */
static int profiler(LocalMotionRuntime *runtime) {
    REQUIRE(
        localmotion_profiler_range_begin(runtime, "localmotion.canary") == 0U,
        "a range began while annotations were disabled"
    );
    localmotion_profiler_range_end(runtime, 0U);
    REQUIRE(
        localmotion_profiler_annotations_enabled(runtime) == 0U,
        "annotations must start off"
    );
    REQUIRE(
        localmotion_profiler_annotations_set(runtime, 1U) ==
            LOCALMOTION_STATUS_OK,
        "annotations on a backend without a profiler must be a no-op"
    );
    /* The task boundary asks this before it builds a range name, so a setter
       that does not reach the query silently unnames every task range. */
    REQUIRE(
        localmotion_profiler_annotations_enabled(runtime) == 1U,
        "the annotations setter must reach the query the boundary reads"
    );
    REQUIRE(
        localmotion_profiler_range_begin(runtime, "localmotion.canary") == 0U,
        "a backend with no profiler must still open no range"
    );
    REQUIRE(
        localmotion_profiler_annotations_set(runtime, 0U) ==
            LOCALMOTION_STATUS_OK,
        "annotations must turn back off"
    );
    return 0;
}

/* The three callbacks PyTorch's pluggable allocator makes, and the query. */
static int allocator(LocalMotionRuntime *runtime) {
    REQUIRE(
        localmotion_pytorch_backend_malloc(0, 0, DEFAULT_STREAM) == NULL,
        "a zero-byte request must return NULL"
    );
    void *const block =
        localmotion_pytorch_backend_malloc((ptrdiff_t)MIB(1), 0, DEFAULT_STREAM);
    REQUIRE(block != NULL, "a 1 MiB request failed");
    LocalMotionAllocation allocation = {0};
    REQUIRE(
        localmotion_pytorch_allocation_for_pointer(
            (uint64_t)(uintptr_t)block, &allocation
        ) == LOCALMOTION_STATUS_OK &&
            allocation.pointer == block &&
            allocation.pool_id == DEVICE_POOL &&
            allocation.requested_bytes == MIB(1),
        "the pointer query does not describe the block"
    );
    localmotion_pytorch_backend_record_stream(block, DEFAULT_STREAM);
    localmotion_pytorch_backend_free(block, (size_t)MIB(1), 0, DEFAULT_STREAM);
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle after the free failed"
    );
    LocalMotionPytorchAdapterStatistics statistics = {0};
    REQUIRE(
        localmotion_pytorch_allocator_statistics(&statistics) ==
                LOCALMOTION_STATUS_OK &&
            statistics.allocation_callbacks == 2U &&
            statistics.zero_size_allocation_callbacks == 1U &&
            statistics.free_callbacks == 1U &&
            statistics.record_stream_callbacks == 1U &&
            statistics.pointer_lookup_failures == 0U &&
            statistics.callback_failures == 0U,
        "the callback counters do not match the calls made"
    );
    return 0;
}

/* A spill-resident object, its lease validated by address and size. */
static int objects(LocalMotionRuntime *runtime) {
    unsigned char payload[4096];
    unsigned char back[4096] = {0};
    for (uint32_t index = 0U; index < sizeof(payload); ++index) {
        payload[index] = (unsigned char)(index * 7U);
    }
    const LocalMotionObjectDescription object = {
        .object_id = OBJECT_ID,
        .size_bytes = sizeof(payload),
        .initial_pool_id = SPILL_POOL,
        .retain_spill_copy = 1U,
        .initially_resident = 1U,
    };
    REQUIRE(
        localmotion_register_object(runtime, &object) == LOCALMOTION_STATUS_OK &&
            localmotion_write_object(
                runtime, OBJECT_ID, SPILL_POOL, payload, sizeof(payload)
            ) == LOCALMOTION_STATUS_OK,
        "registering a spill-resident object failed"
    );
    LocalMotionObjectLocationSnapshot location = {0};
    REQUIRE(
        localmotion_object_location_snapshot(
            runtime, OBJECT_ID, SPILL_POOL, &location
        ) == LOCALMOTION_STATUS_OK &&
            location.has_lease && location.current &&
            location.pointer != NULL,
        "the registered object has no current spill lease"
    );
    const uint64_t address = (uint64_t)(uintptr_t)location.pointer;
    REQUIRE(
        localmotion_pytorch_validate_object_binding(
            SPILL_POOL, OBJECT_ID, address, sizeof(payload)
        ) == LOCALMOTION_STATUS_OK,
        "the lease's own address failed validation"
    );
    REQUIRE(
        localmotion_pytorch_validate_object_binding(
            SPILL_POOL, OBJECT_ID, address + 1U, sizeof(payload)
        ) == LOCALMOTION_STATUS_INVALID_STATE,
        "a wrong address passed validation"
    );
    REQUIRE(
        localmotion_pytorch_validate_object_binding(
            SPILL_POOL, OBJECT_ID, address, sizeof(payload) - 1U
        ) == LOCALMOTION_STATUS_INVALID_STATE,
        "a wrong size passed validation"
    );
    REQUIRE(
        localmotion_read_object(
            runtime, OBJECT_ID, SPILL_POOL, back, sizeof(back)
        ) == LOCALMOTION_STATUS_OK &&
            memcmp(payload, back, sizeof(back)) == 0,
        "the object does not read back what was written"
    );
    const LocalMotionObjectDescription placeholder = {
        .object_id = OBJECT_ID + 1U,
        .size_bytes = 512U,
    };
    REQUIRE(
        localmotion_register_object(runtime, &placeholder) ==
            LOCALMOTION_STATUS_OK,
        "registering a placeholder failed"
    );
    REQUIRE(
        localmotion_unregister_object(runtime, OBJECT_ID + 1U) ==
            LOCALMOTION_STATUS_OK,
        "unregistering the placeholder failed"
    );
    return 0;
}

static void retain_shard(void *context) { ++*(int *)context; }
static void release_shard(void *context) { --*(int *)context; }

static int unused_shard_transfer(
    void *context, const LocalMotionBackend *backend,
    LocalMotionBackendStream stream, uint8_t fetch,
    void *destination, const void *source,
    LocalMotionTransferCopy copy, void *copy_context
) {
    (void)context; (void)backend; (void)stream; (void)fetch;
    (void)copy; (void)copy_context;
    (void)destination; (void)source;
    return -1; /* This test never fetches or evicts. */
}

/* Host views must expose the stored shard, never the full execution extent. */
static int shard_locations(LocalMotionRuntime *runtime) {
    int references = 0;
    const LocalMotionObjectTransfer transfer = {
        .spill_size_bytes = 32U, .context = &references,
        .retain = retain_shard, .release = release_shard,
        .enqueue = unused_shard_transfer,
    };
    const LocalMotionObjectDescription object = {
        .object_id = OBJECT_ID + 2U, .size_bytes = 256U,
        .initial_pool_id = SPILL_POOL, .initially_resident = 1U,
        .retain_spill_copy = 1U, .transfer = &transfer,
    };
    LocalMotionObjectLocationSnapshot host = {0}, device = {0};
    LocalMotionObjectSnapshot logical = {0};
    REQUIRE(
        localmotion_register_object(runtime, &object) == LOCALMOTION_STATUS_OK &&
            references == 1 &&
            localmotion_object_snapshot(runtime, object.object_id, &logical) ==
                LOCALMOTION_STATUS_OK &&
            localmotion_object_location_snapshot(runtime, object.object_id,
                SPILL_POOL, &host) == LOCALMOTION_STATUS_OK &&
            localmotion_object_location_snapshot(runtime, object.object_id,
                DEVICE_POOL, &device) == LOCALMOTION_STATUS_OK,
        "cannot inspect sharded storage"
    );
    REQUIRE(
        logical.size_bytes == 256U && device.size_bytes == 256U &&
            host.size_bytes == 32U && host.has_lease && host.current,
        "location snapshot must distinguish host and execution bytes"
    );
    const uint64_t address = (uint64_t)(uintptr_t)host.pointer;
    REQUIRE(
        localmotion_pytorch_validate_object_binding(SPILL_POOL, object.object_id,
            address, 32U) == LOCALMOTION_STATUS_OK &&
        localmotion_pytorch_validate_object_binding(SPILL_POOL, object.object_id,
            address, 256U) == LOCALMOTION_STATUS_INVALID_STATE,
        "host view must not expose bytes outside its shard"
    );
    unsigned char payload[32] = {17}, copy[32] = {0};
    REQUIRE(
        localmotion_write_object(runtime, object.object_id, SPILL_POOL,
            payload, sizeof(payload)) == LOCALMOTION_STATUS_OK &&
        localmotion_read_object(runtime, object.object_id, SPILL_POOL,
            copy, sizeof(copy)) == LOCALMOTION_STATUS_OK &&
        memcmp(payload, copy, sizeof(copy)) == 0 &&
        localmotion_unregister_object(runtime, object.object_id) ==
            LOCALMOTION_STATUS_OK && references == 0,
        "shard bytes or transfer-descriptor ownership were not preserved"
    );
    return 0;
}

/* Allocation scopes outside any task, ended and aborted. */
static int scopes(LocalMotionRuntime *runtime) {
    const uint64_t scope_id = LOCALMOTION_PYTORCH_MEASUREMENT_SCOPE_BASE | 3U;
    /* A scope names a plan that exists, so this opens one to name. */
    uint64_t plan_id = 0U;
    REQUIRE(
        localmotion_runtime_next_plan_id(runtime, &plan_id) ==
                LOCALMOTION_STATUS_OK &&
            plan_id != 0U,
        "taking a plan id failed"
    );
    LocalMotionPlan *scope_plan = NULL;
    const LocalMotionPlanDescription roles = {
        .plan_id = plan_id,
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    REQUIRE(
        localmotion_plan_create(runtime, &roles, &scope_plan) ==
            LOCALMOTION_STATUS_OK,
        "creating a plan for the scope failed"
    );
    REQUIRE(
        localmotion_runtime_plan(runtime, plan_id) == scope_plan,
        "the registry does not name the plan it was given"
    );
    REQUIRE(
        localmotion_pytorch_allocation_scope_begin(0U, scope_id) ==
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
        "a scope that names no plan must be refused"
    );
    REQUIRE(
        localmotion_pytorch_allocation_scope_begin(plan_id + 1000U, scope_id) ==
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
        "a scope naming a plan that does not exist must be refused"
    );
    REQUIRE(
        localmotion_pytorch_allocation_scope_begin(plan_id, scope_id) ==
            LOCALMOTION_STATUS_OK,
        "opening an allocation scope failed"
    );
    REQUIRE(
        localmotion_pytorch_allocation_scope_begin(plan_id, scope_id) ==
            LOCALMOTION_STATUS_INVALID_STATE,
        "a nested scope must be refused"
    );
    void *const probe = localmotion_pytorch_backend_malloc(4096, 0, DEFAULT_STREAM);
    REQUIRE(probe != NULL, "a request inside a scope failed");
    localmotion_pytorch_backend_free(probe, 4096U, 0, DEFAULT_STREAM);
    REQUIRE(
        localmotion_pytorch_allocation_scope_end(scope_id, 0U) ==
            LOCALMOTION_STATUS_OK,
        "closing the scope failed"
    );
    REQUIRE(
        localmotion_pytorch_allocation_scope_begin(plan_id, scope_id + 1U) ==
            LOCALMOTION_STATUS_OK,
        "opening a second scope failed"
    );
    localmotion_pytorch_allocation_scope_abort();
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle after the scopes failed"
    );
    localmotion_plan_destroy(scope_plan);
    /* The record is gone; the id is not reusable and still answers. */
    LocalMotionPlanState state = LOCALMOTION_PLAN_STATE_UNKNOWN;
    REQUIRE(
        localmotion_runtime_plan_state(runtime, plan_id, &state) ==
                LOCALMOTION_STATUS_OK &&
            state == LOCALMOTION_PLAN_STATE_DESTROYED,
        "a destroyed plan's id must report DESTROYED"
    );
    REQUIRE(
        localmotion_runtime_plan(runtime, plan_id) == NULL,
        "a destroyed plan must not still be named"
    );
    return 0;
}

/* The task boundary: before, an allocation, after; then abort. */
static int tasks(LocalMotionRuntime *runtime) {
    const LocalMotionTaskDescription task = {
        .task_id = 1U,
        .trace_label = "example_0000.stage_0000.save.forward",
    };
    REQUIRE(
        localmotion_test_admit_task(runtime, &task) == LOCALMOTION_STATUS_OK,
        "admitting a task with no inputs failed"
    );
    const uintptr_t handle =
        (uintptr_t)localmotion_test_task_handle(runtime, task.task_id);
    REQUIRE(handle != 0U, "the admitted task has no handle");
    const LocalMotionObjectBinding *bindings = NULL;
    uint32_t binding_count = 99U;
    REQUIRE(
        localmotion_pytorch_before_task_handle(
            handle, 0U, &bindings, &binding_count
        ) == LOCALMOTION_STATUS_OK &&
            binding_count == 0U,
        "before_task failed for a task with no inputs"
    );
    REQUIRE(
        localmotion_pytorch_before_task_handle(
            handle, 0U, &bindings, &binding_count
        ) == LOCALMOTION_STATUS_INVALID_STATE,
        "a nested before_task must be refused"
    );
    void *const scratch = localmotion_pytorch_backend_malloc(1024, 0, DEFAULT_STREAM);
    REQUIRE(scratch != NULL, "a request inside a task failed");
    localmotion_pytorch_backend_free(scratch, 1024U, 0, DEFAULT_STREAM);
    REQUIRE(
        localmotion_pytorch_after_task_handle(handle, 0U) ==
            LOCALMOTION_STATUS_OK,
        "after_task failed"
    );
    REQUIRE(
        localmotion_pytorch_before_task_handle(
            handle, 0U, &bindings, &binding_count
        ) == LOCALMOTION_STATUS_OK,
        "the task could not run a second time"
    );
    REQUIRE(
        localmotion_pytorch_abort_task_handle(handle) == LOCALMOTION_STATUS_OK,
        "abort_task failed"
    );
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle after the task failed"
    );
    return 0;
}

/* A placement fetch with no kernel, then an acquisition handed to the caller. */
static int placement_and_acquisition(LocalMotionRuntime *runtime) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    REQUIRE(record != NULL, "no test plan");
    REQUIRE(
        localmotion_test_bind_object(record, OBJECT_ID) == LOCALMOTION_STATUS_OK,
        "binding the object to the plan failed"
    );
    const LocalMotionRuntimeAction fetch = {
        .object_id = OBJECT_ID,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskHandle *placement = NULL;
    REQUIRE(
        localmotion_test_admit_actions(record->plan, 2U, &fetch, 1U, &placement) ==
                LOCALMOTION_STATUS_OK &&
            placement != NULL,
        "admitting the placement fetch failed"
    );
    /* The adapter's boundaries take the caller's name for the stream. */
    const LocalMotionObjectBinding *placement_bindings = NULL;
    uint32_t placement_binding_count = 0U;
    REQUIRE(
        localmotion_pytorch_before_task_handle(
            (uintptr_t)placement, 0U, &placement_bindings, &placement_binding_count
        ) == LOCALMOTION_STATUS_OK &&
            placement_binding_count == 0U &&
            localmotion_pytorch_after_task_handle((uintptr_t)placement, 0U) ==
                LOCALMOTION_STATUS_OK,
        "running the placement fetch failed"
    );
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle after the placement fetch failed"
    );
    const uint64_t object_id = OBJECT_ID;
    const LocalMotionObjectAcquisitionHandle *acquisition = NULL;
    REQUIRE(
        localmotion_plan_admit_object_acquisition(
            record->plan, &object_id, 1U, &acquisition
        ) == LOCALMOTION_STATUS_OK &&
            acquisition != NULL,
        "admitting the acquisition failed"
    );
    LocalMotionObjectBinding binding = {0};
    REQUIRE(
        localmotion_acquire_objects_handle(
            runtime, acquisition, 0U, &binding, 1U
        ) == LOCALMOTION_STATUS_OK &&
            binding.object_id == OBJECT_ID && binding.pointer != NULL,
        "acquiring the object for the default stream failed"
    );
    LocalMotionAllocation caller = {0};
    REQUIRE(
        localmotion_pytorch_transfer_acquired_object_to_caller(
            (uintptr_t)acquisition,
            0U,
            0U,
            (uint64_t)(uintptr_t)binding.pointer,
            binding.generation,
            binding.allocation_id,
            &caller
        ) == LOCALMOTION_STATUS_OK &&
            caller.pointer == binding.pointer &&
            caller.allocation_id == binding.allocation_id,
        "handing the acquired object to the caller failed"
    );
    REQUIRE(
        localmotion_pytorch_release_caller_allocation(
            caller.allocation_id, 0U
        ) == LOCALMOTION_STATUS_OK,
        "releasing the caller's allocation failed"
    );
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle after the handoff failed"
    );
    return 0;
}

/* Transfer calibration through the adapter, and the measurements it leaves. */
static int calibration(LocalMotionRuntime *runtime) {
    const LocalMotionTransferRouteKey keys[2] = {
        {.source_pool_id = SPILL_POOL, .destination_pool_id = DEVICE_POOL},
        {.source_pool_id = DEVICE_POOL, .destination_pool_id = SPILL_POOL},
    };
    const LocalMotionTransferCalibrationConfig config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .small_copy_bytes = 4096U,
        .large_copy_bytes = MIB(1),
        .warmup_copies = 1U,
        .measured_copies = 2U,
        .provenance = LOCALMOTION_TRANSFER_PROFILE_RECALIBRATION,
    };
    REQUIRE(
        localmotion_runtime_calibrate_transfer_capabilities(
            runtime, &config, keys, 2U
        ) == LOCALMOTION_STATUS_OK,
        "transfer calibration failed"
    );
    /* The runtime keeps one measurement per ordered pool pair: a 2 x 2 matrix,
     * indexed source * pool_count + destination. */
    uint32_t count = 0U;
    uint64_t generation = 0U;
    REQUIRE(
        localmotion_runtime_transfer_profiles(
            runtime, NULL, 0U, &count, &generation
        ) == LOCALMOTION_STATUS_OK &&
            count == 4U,
        "the measurement count is not the pool-pair matrix"
    );
    LocalMotionTransferProfile measurements[4] = {{0}};
    REQUIRE(
        localmotion_runtime_transfer_profiles(
            runtime, measurements, 4U, &count, &generation
        ) == LOCALMOTION_STATUS_OK &&
            count == 4U && generation == 1U,
        "the measurements are unreadable after one calibration"
    );
    const LocalMotionTransferProfile *fetch = &measurements[SPILL_POOL * 2 + DEVICE_POOL];
    const LocalMotionTransferProfile *evict = &measurements[DEVICE_POOL * 2 + SPILL_POOL];
    REQUIRE(
        fetch->calibrated && evict->calibrated &&
            fetch->bandwidth_bytes_per_second != 0U &&
            evict->bandwidth_bytes_per_second != 0U,
        "the two routes are not calibrated"
    );
    return 0;
}

/* A refusal the adapter makes itself, kept as the first failure. */
static int failure(void) {
    localmotion_pytorch_backend_free(
        (void *)(uintptr_t)0x10U, 16U, 1, DEFAULT_STREAM
    );
    LocalMotionPytorchAdapterFailure latched = {0};
    REQUIRE(
        localmotion_pytorch_allocator_failure(&latched) ==
                LOCALMOTION_STATUS_INVALID_ARGUMENT &&
            latched.status == LOCALMOTION_STATUS_INVALID_ARGUMENT &&
            latched.device_ordinal == 1 && latched.address == 0x10U &&
            latched.requested_bytes == 16U,
        "the wrong-device free was not latched as INVALID_ARGUMENT"
    );
    REQUIRE(
        localmotion_pytorch_recover_no_progress() != LOCALMOTION_STATUS_OK,
        "recovery must be refused when the latched failure is not NO_PROGRESS"
    );
    REQUIRE(
        localmotion_pytorch_seal_physical_budget(DEVICE_BUDGET_BYTES, 8U) ==
            LOCALMOTION_STATUS_PLAN_VIOLATION,
        "sealing with headroom above the reservation must be refused"
    );
    REQUIRE(
        localmotion_pytorch_allocator_failure(&latched) ==
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
        "the first failure was overwritten by a later one"
    );
    LocalMotionPytorchAdapterStatistics statistics = {0};
    REQUIRE(
        localmotion_pytorch_allocator_statistics(&statistics) ==
                LOCALMOTION_STATUS_OK &&
            statistics.callback_failures == 1U,
        "the callback failure was not counted"
    );
    return 0;
}

/* Close is deterministic and idempotent, and everything after it says so. */
static int close_adapter(LocalMotionRuntime *runtime) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    REQUIRE(record != NULL, "the test plan is gone");
    REQUIRE(
        localmotion_plan_close(record->plan) == LOCALMOTION_STATUS_OK,
        "closing the test plan failed"
    );
    localmotion_plan_destroy(record->plan);
    record->plan = NULL;
    record->runtime = NULL;
    record->task_count = 0U;
    REQUIRE(
        localmotion_unregister_object(runtime, OBJECT_ID) ==
            LOCALMOTION_STATUS_OK,
        "unregistering the object failed"
    );
    REQUIRE(
        localmotion_runtime_wait_idle(runtime) == LOCALMOTION_STATUS_OK,
        "wait_idle before close failed"
    );
    REQUIRE(
        localmotion_pytorch_allocator_close() == LOCALMOTION_STATUS_OK,
        "close failed"
    );
    REQUIRE(
        localmotion_pytorch_allocator_close() == LOCALMOTION_STATUS_OK,
        "a second close must be idempotent"
    );
    uintptr_t handle = 1U;
    REQUIRE(
        localmotion_pytorch_runtime_handle(&handle) ==
                LOCALMOTION_STATUS_CLOSED &&
            handle == 0U,
        "runtime_handle after close must say CLOSED"
    );
    LocalMotionPytorchAdapterStatistics statistics = {0};
    REQUIRE(
        localmotion_pytorch_allocator_statistics(&statistics) ==
            LOCALMOTION_STATUS_CLOSED,
        "statistics after close must say CLOSED"
    );
    REQUIRE(
        localmotion_pytorch_validate_object_binding(
            SPILL_POOL, OBJECT_ID, 0U, 0U
        ) == LOCALMOTION_STATUS_CLOSED,
        "validation after close must say CLOSED"
    );
    LocalMotionBackendPhysicalMemory memory = {0};
    REQUIRE(
        localmotion_pytorch_physical_memory(&memory) ==
            LOCALMOTION_STATUS_CLOSED,
        "physical memory after close must say CLOSED"
    );
    /* A callback after close returns without touching the released runtime. */
    localmotion_pytorch_backend_free(
        (void *)(uintptr_t)0x10U, 16U, 0, DEFAULT_STREAM
    );
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(
            stderr,
            "usage: pytorch_adapter_canary <mock backend shared object>\n"
        );
        return 1;
    }
    if (before_bootstrap() != 0 || bootstrap(argv[1]) != 0) {
        return 1;
    }
    uintptr_t handle = 0U;
    if (localmotion_pytorch_runtime_handle(&handle) != LOCALMOTION_STATUS_OK ||
        handle == 0U) {
        fprintf(stderr, "pytorch adapter canary: no runtime after bootstrap\n");
        return 1;
    }
    LocalMotionRuntime *const runtime = (LocalMotionRuntime *)handle;
    if (ledger() != 0 || profiler(runtime) != 0 || allocator(runtime) != 0 ||
        objects(runtime) != 0 || shard_locations(runtime) != 0 ||
        scopes(runtime) != 0 || tasks(runtime) != 0 ||
        placement_and_acquisition(runtime) != 0 || calibration(runtime) != 0 ||
        failure() != 0 ||
        close_adapter(runtime) != 0) {
        return 1;
    }
    return 0;
}
