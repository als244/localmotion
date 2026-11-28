/* The accelerator backend end to end: the contract table over the real driver,
 * a runtime built on it, one fetch and one evict of a payload, and the byte
 * round trip that proves the copies. Needs a device. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <localmotion/backend.h>
#include <localmotion/runtime.h>

#define PAYLOAD_BYTES (4U << 20U)

#define FAIL(stage_)                                                         \
    do {                                                                     \
        fprintf(stderr, "device backend canary failed at %s\n", (stage_));  \
        return EXIT_FAILURE;                                                 \
    } while (0)

int main(void) {
    const LocalMotionBackendConfig backend_config = {
        .abi_version = LOCALMOTION_BACKEND_ABI_VERSION,
        .device_ordinal = 0,
    };
    LocalMotionBackend backend = {0};
    if (localmotion_backend_create(&backend_config, &backend) != 0) {
        FAIL("backend creation");
    }
    LocalMotionBackendCapabilities capabilities = {0};
    if (backend.capabilities(backend.state, &capabilities) != 0 ||
        capabilities.minimum_alignment == 0U || capabilities.provider[0] == '\0') {
        FAIL("capabilities");
    }
    LocalMotionBackendPhysicalMemory physical = {0};
    if (backend.physical_memory(backend.state, &physical) != 0 ||
        physical.device_total_bytes == 0U) {
        FAIL("physical memory");
    }
    const LocalMotionMemoryPoolDescription pools[2] = {
        {
            .pool_id = 0U,
            .kind = LOCALMOTION_POOL_DEVICE,
            .capacity_bytes = 16U << 20U,
            .minimum_alignment = capabilities.minimum_alignment,
        },
        {
            .pool_id = 1U,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = 16U << 20U,
            .minimum_alignment = 1U,
        },
    };
    const LocalMotionTransferRouteDescription routes[2] = {
        {.route_id = 0U, .name = "fetch", .source_pool_id = 1U, .destination_pool_id = 0U},
        {.route_id = 1U, .name = "evict", .source_pool_id = 0U, .destination_pool_id = 1U},
    };
    const LocalMotionRuntimeConfig runtime_config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .backend = &backend,
        .pools = pools,
        .pool_count = 2U,
        .routes = routes,
        .route_count = 2U,
        .worker_poll_nanoseconds = 1000U,
    };
    LocalMotionRuntime *runtime = NULL;
    if (localmotion_runtime_create(&runtime_config, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_reserve_event_leases(runtime, 8U) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_reserve_event_leases(runtime, 12U) !=
            LOCALMOTION_STATUS_OK) {
        FAIL("runtime creation or event reservation");
    }
    LocalMotionBackendStream compute = 0U;
    if (backend.create_stream(backend.state, &compute) != 0) {
        FAIL("compute stream");
    }
    unsigned char *original = malloc(PAYLOAD_BYTES);
    unsigned char *restored = calloc(PAYLOAD_BYTES, 1U);
    if (original == NULL || restored == NULL) {
        FAIL("host payload allocation");
    }
    for (uint64_t index = 0U; index < PAYLOAD_BYTES; ++index) {
        original[index] = (unsigned char)((index * 17U + 29U) & 0xffU);
    }
    const LocalMotionObjectDescription object = {
        .object_id = 1U,
        .size_bytes = PAYLOAD_BYTES,
        .initial_version = 1U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    LocalMotionPlan *plan = NULL;
    uint64_t plan_id = 0U;
    if (localmotion_runtime_next_plan_id(runtime, &plan_id) !=
            LOCALMOTION_STATUS_OK) {
        FAIL("plan id");
    }
    const LocalMotionPlanDescription plan_description = {
        .plan_id = plan_id,
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    LocalMotionObjectHandle *object_handle = NULL;
    /* The initial fetch, as a task with no kernel between its boundaries. */
    const LocalMotionTaskDescription initial_fetch = {
        .task_id = 0U,
        .actions = &fetch,
        .action_count = 1U,
    };
    const LocalMotionTaskHandle *initial_actions = NULL;
    const LocalMotionObjectBinding *initial_bindings = NULL;
    uint32_t initial_binding_count = 0U;
    if (localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_write_object(
            runtime, object.object_id, 1U, original, PAYLOAD_BYTES
        ) != LOCALMOTION_STATUS_OK || localmotion_plan_create(
            runtime, &plan_description, &plan
        ) != LOCALMOTION_STATUS_OK || localmotion_object_handle_acquire(
            runtime, object.object_id, &object_handle
        ) != LOCALMOTION_STATUS_OK || localmotion_plan_bind_object(
            plan, object.object_id, object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK || localmotion_object_handle_release(
            object_handle
        ) != LOCALMOTION_STATUS_OK || localmotion_plan_admit_task(
            plan, &initial_fetch, &initial_actions
        ) != LOCALMOTION_STATUS_OK || localmotion_before_task_handle(
            runtime, initial_actions, compute, &initial_bindings,
            &initial_binding_count
        ) != LOCALMOTION_STATUS_OK || localmotion_after_task_handle(
            runtime, initial_actions, compute
        ) != LOCALMOTION_STATUS_OK) {
        FAIL("initial object registration or fetch submission");
    }
    const uint64_t input_object_id = object.object_id;
    const LocalMotionRuntimeAction evict = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 1U,
        .input_object_ids = &input_object_id,
        .input_count = 1U,
        .actions = &evict,
        .action_count = 1U,
    };
    const LocalMotionTaskHandle *task_handle = NULL;
    const LocalMotionObjectBinding *bindings = NULL;
    uint32_t binding_count = 0U;
    if (localmotion_plan_admit_task(plan, &task, &task_handle) !=
            LOCALMOTION_STATUS_OK || localmotion_before_task_handle(
            runtime,
            task_handle,
            compute,
            &bindings,
            &binding_count
        ) != LOCALMOTION_STATUS_OK ||
        binding_count != 1U || bindings == NULL ||
        bindings[0].pointer == NULL ||
        bindings[0].authoritative_version != 1U) {
        FAIL("fetch readiness");
    }
    const LocalMotionStatus after_status = localmotion_after_task_handle(
        runtime, task_handle, compute
    );
    const LocalMotionStatus idle_status = after_status ==
            LOCALMOTION_STATUS_OK
        ? localmotion_runtime_wait_idle(runtime)
        : after_status;
    const LocalMotionStatus read_status = idle_status ==
            LOCALMOTION_STATUS_OK
        ? localmotion_read_object(
            runtime, object.object_id, 1U, restored, PAYLOAD_BYTES
        )
        : idle_status;
    if (after_status != LOCALMOTION_STATUS_OK ||
        idle_status != LOCALMOTION_STATUS_OK ||
        read_status != LOCALMOTION_STATUS_OK ||
        memcmp(original, restored, PAYLOAD_BYTES) != 0) {
        LocalMotionRuntimeFailure failure = {0};
        (void)localmotion_runtime_failure(runtime, &failure);
        fprintf(
            stderr,
            "after=%u idle=%u read=%u failure=%u task=%llu object=%llu\n",
            (unsigned)after_status,
            (unsigned)idle_status,
            (unsigned)read_status,
            (unsigned)failure.status,
            (unsigned long long)failure.task_id,
            (unsigned long long)failure.object_id
        );
        FAIL("fetch, evict, and read round trip");
    }
    LocalMotionRuntimeStatistics runtime_statistics = {0};
    LocalMotionBackendStatistics statistics = {0};
    if (localmotion_runtime_statistics(runtime, &runtime_statistics) !=
            LOCALMOTION_STATUS_OK) {
        FAIL("runtime statistics");
    }
    backend.statistics(backend.state, &statistics);
    if (statistics.copies_host_to_device != 1U ||
        statistics.copies_device_to_host != 1U ||
        statistics.bytes_host_to_device != PAYLOAD_BYTES ||
        statistics.bytes_device_to_host != PAYLOAD_BYTES ||
        runtime_statistics.event_lease_driver_creates != 12U ||
        runtime_statistics.event_lease_sealed != 1U) {
        fprintf(
            stderr,
            "h2d=%llu d2h=%llu creates=%llu sealed=%llu\n",
            (unsigned long long)statistics.copies_host_to_device,
            (unsigned long long)statistics.copies_device_to_host,
            (unsigned long long)runtime_statistics.event_lease_driver_creates,
            (unsigned long long)runtime_statistics.event_lease_sealed
        );
        FAIL("copy and event accounting");
    }
    if (localmotion_runtime_close(runtime) != LOCALMOTION_STATUS_OK) {
        FAIL("runtime close");
    }
    localmotion_runtime_destroy(runtime);
    if (backend.destroy_stream(backend.state, compute) != 0) {
        FAIL("compute stream teardown");
    }
    backend.statistics(backend.state, &statistics);
    if (statistics.events_created != statistics.events_destroyed ||
        statistics.streams_created != statistics.streams_destroyed ||
        statistics.device_allocations != statistics.device_frees ||
        statistics.pinned_host_registrations != statistics.pinned_host_unregistrations) {
        FAIL("every driver resource was returned");
    }
    localmotion_backend_destroy(&backend);
    free(original);
    free(restored);
    printf("device backend canary: ok (%s)\n", capabilities.provider);
    return EXIT_SUCCESS;
}
