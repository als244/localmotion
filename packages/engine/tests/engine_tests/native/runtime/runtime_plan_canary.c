#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include "runtime_test.h"

static LocalMotionStatus canary_before_task(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream stream,
    LocalMotionObjectBinding *bindings,
    uint32_t binding_capacity
) {
    const LocalMotionObjectBinding *borrowed = NULL;
    uint32_t count = 0U;
    LocalMotionStatus status = localmotion_before_task_handle(
        runtime, handle, stream, &borrowed, &count
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    if (count > binding_capacity) {
        (void)localmotion_abort_task_handle(runtime, handle);
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (count != 0U) {
        if (bindings == NULL || borrowed == NULL) {
            (void)localmotion_abort_task_handle(runtime, handle);
            return LOCALMOTION_STATUS_INVALID_ARGUMENT;
        }
        for (uint32_t index = 0U; index < count; ++index) {
            bindings[index] = borrowed[index];
        }
    }
    return LOCALMOTION_STATUS_OK;
}

typedef struct ConcurrentTaskInvocation {
    LocalMotionRuntime *runtime;
    const LocalMotionTaskHandle *handle;
    LocalMotionBackendStream stream;
    _Atomic uint32_t *ready;
    _Atomic uint8_t *release;
    LocalMotionStatus before_status;
    LocalMotionStatus after_status;
} ConcurrentTaskInvocation;

static void *run_concurrent_task(void *state) {
    ConcurrentTaskInvocation *invocation = state;
    invocation->before_status = canary_before_task(
        invocation->runtime,
        invocation->handle,
        invocation->stream,
        NULL,
        0U
    );
    (void)atomic_fetch_add_explicit(
        invocation->ready, 1U, memory_order_release
    );
    while (atomic_load_explicit(
               invocation->release, memory_order_acquire
           ) == 0U) {
        atomic_signal_fence(memory_order_seq_cst);
    }
    invocation->after_status = invocation->before_status ==
            LOCALMOTION_STATUS_OK
        ? localmotion_after_task_handle(
              invocation->runtime, invocation->handle, invocation->stream
          )
        : invocation->before_status;
    return NULL;
}

static void await_ready(_Atomic uint32_t *ready, uint32_t count) {
    while (atomic_load_explicit(ready, memory_order_acquire) < count) {
        atomic_signal_fence(memory_order_seq_cst);
    }
}

static int distinct_task_handles_overlap(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *first_handle,
    LocalMotionBackendStream first_stream,
    const LocalMotionTaskHandle *second_handle,
    LocalMotionBackendStream second_stream
) {
    _Atomic uint32_t ready = 0U;
    _Atomic uint8_t release = 0U;
    ConcurrentTaskInvocation invocations[2] = {
        {
            .runtime = runtime,
            .handle = first_handle,
            .stream = first_stream,
            .ready = &ready,
            .release = &release,
        },
        {
            .runtime = runtime,
            .handle = second_handle,
            .stream = second_stream,
            .ready = &ready,
            .release = &release,
        },
    };
    pthread_t threads[2];
    const int first_started = pthread_create(
        &threads[0], NULL, run_concurrent_task, &invocations[0]
    ) == 0;
    const int second_started = pthread_create(
        &threads[1], NULL, run_concurrent_task, &invocations[1]
    ) == 0;
    int failed = !first_started || !second_started;
    if (!failed) {
        await_ready(&ready, 2U);
        failed = invocations[0].before_status != LOCALMOTION_STATUS_OK ||
            invocations[1].before_status != LOCALMOTION_STATUS_OK;
    }
    atomic_store_explicit(&release, 1U, memory_order_release);
    failed = (first_started && pthread_join(threads[0], NULL) != 0) ||
        (second_started && pthread_join(threads[1], NULL) != 0) || failed ||
        (first_started && invocations[0].after_status !=
            LOCALMOTION_STATUS_OK) ||
        (second_started && invocations[1].after_status !=
            LOCALMOTION_STATUS_OK);
    return failed ? -1 : 0;
}

static int same_task_handle_rejects_overlap(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream owner_stream,
    LocalMotionBackendStream competing_stream
) {
    _Atomic uint32_t ready = 0U;
    _Atomic uint8_t release = 0U;
    ConcurrentTaskInvocation invocation = {
        .runtime = runtime,
        .handle = handle,
        .stream = owner_stream,
        .ready = &ready,
        .release = &release,
    };
    pthread_t thread;
    if (pthread_create(&thread, NULL, run_concurrent_task, &invocation) != 0) {
        return -1;
    }
    await_ready(&ready, 1U);
    int failed = invocation.before_status != LOCALMOTION_STATUS_OK ||
        canary_before_task(
            runtime, handle, competing_stream, NULL, 0U
        ) != LOCALMOTION_STATUS_INVALID_STATE;
    atomic_store_explicit(&release, 1U, memory_order_release);
    failed = pthread_join(thread, NULL) != 0 || failed ||
        invocation.after_status != LOCALMOTION_STATUS_OK;
    return failed ? -1 : 0;
}

static int runtime_accepts_generic_and_sparse_topologies(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }

    LocalMotionMockRuntimeTopology single_pool;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &single_pool
    );
    single_pool.runtime.pool_count = 1U;
    single_pool.runtime.routes = NULL;
    single_pool.runtime.route_count = 0U;
    LocalMotionRuntime *runtime = NULL;
    int failed = localmotion_runtime_create(&single_pool.runtime, &runtime) !=
        LOCALMOTION_STATUS_OK;
    localmotion_runtime_destroy(runtime);
    runtime = NULL;

    LocalMotionMemoryPoolDescription pools[3] = {
        {
            .pool_id = 0U,
            .kind = LOCALMOTION_POOL_DEVICE,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
        {
            .pool_id = 1U,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
        {
            .pool_id = 2U,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
    };
    const LocalMotionTransferRouteDescription route = {
        .route_id = 0U,
        .name = "sparse_fetch",
        .source_pool_id = 2U,
        .destination_pool_id = 0U,
    };
    const LocalMotionRuntimeConfig sparse = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .backend = &mock,
        .pools = pools,
        .pool_count = 3U,
        .routes = &route,
        .route_count = 1U,
        .worker_poll_nanoseconds = 1000U,
    };
    LocalMotionPlan *plan = NULL;
    const LocalMotionPlanDescription invalid_plan = {
        .execution_pool_id = 0U,
        .spill_pool_id = 2U,
        .fetch_route_id = 0U,
        .evict_route_id = 0U,
    };
    LocalMotionBackendStream compute = 0U;
    LocalMotionAllocation allocation = {0};
    failed = failed || localmotion_runtime_create(&sparse, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0 ||
        localmotion_memory_pool_allocate(
            runtime, 2U, 64U, 16U, compute, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        allocation.pool_id != 2U ||
        localmotion_memory_pool_free(
            runtime, 2U, allocation.allocation_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &invalid_plan, &plan) !=
            LOCALMOTION_STATUS_INVALID_ARGUMENT ||
        plan != NULL;
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int plan_ids_name_one_plan_for_the_life_of_the_runtime(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *first = NULL;
    LocalMotionPlan *reuse = NULL;
    LocalMotionPlan *unissued = NULL;
    LocalMotionPlan *unnamed = NULL;
    LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
        LOCALMOTION_STATUS_OK;
    uint64_t taken = 0U;
    uint64_t next = 0U;
    if (!failed) {
        failed = localmotion_runtime_next_plan_id(runtime, &taken) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_runtime_next_plan_id(runtime, &next) !=
                LOCALMOTION_STATUS_OK ||
            taken == 0U || next == taken;
    }
    if (!failed) {
        roles.plan_id = taken;
        failed = localmotion_plan_create(runtime, &roles, &first) !=
            LOCALMOTION_STATUS_OK;
    }
    if (!failed) {
        /* The same id while the first plan is live: refused, because a lease
         * recording it would name two plans. */
        failed = localmotion_plan_create(runtime, &roles, &reuse) !=
                LOCALMOTION_STATUS_INVALID_ARGUMENT ||
            reuse != NULL;
    }
    if (!failed) {
        /* An id this runtime never issued, and no id at all. */
        roles.plan_id = next + 1000U;
        failed = localmotion_plan_create(runtime, &roles, &unissued) !=
                LOCALMOTION_STATUS_INVALID_ARGUMENT ||
            unissued != NULL;
    }
    if (!failed) {
        roles.plan_id = 0U;
        failed = localmotion_plan_create(runtime, &roles, &unnamed) !=
                LOCALMOTION_STATUS_INVALID_ARGUMENT ||
            unnamed != NULL;
    }
    LocalMotionPlanState state = LOCALMOTION_PLAN_STATE_UNKNOWN;
    if (!failed) {
        failed = localmotion_runtime_plan_state(runtime, taken, &state) !=
                LOCALMOTION_STATUS_OK ||
            state != LOCALMOTION_PLAN_STATE_LIVE ||
            /* Taken but never created with: still nobody's. */
            localmotion_runtime_plan_state(runtime, next, &state) !=
                LOCALMOTION_STATUS_OK ||
            state != LOCALMOTION_PLAN_STATE_UNKNOWN;
    }
    if (!failed) {
        /* Closing and destroying the holder does not put its id back in
         * circulation, and the id stays answerable after the plan record is
         * gone: that is what lets a lease which outlived its plan be named as
         * that plan's rather than as some later plan's. */
        failed = localmotion_plan_close(first) != LOCALMOTION_STATUS_OK ||
            localmotion_plan_id(first) != taken ||
            /* Closed with the record still there, which is what separates
               this state from DESTROYED. */
            localmotion_runtime_plan_state(runtime, taken, &state) !=
                LOCALMOTION_STATUS_OK ||
            state != LOCALMOTION_PLAN_STATE_CLOSED ||
            localmotion_runtime_plan(runtime, taken) != first;
        localmotion_plan_destroy(first);
        first = NULL;
        if (!failed) {
            roles.plan_id = taken;
            failed = localmotion_runtime_plan_state(runtime, taken, &state) !=
                    LOCALMOTION_STATUS_OK ||
                state != LOCALMOTION_PLAN_STATE_DESTROYED ||
                localmotion_runtime_plan(runtime, taken) != NULL ||
                localmotion_plan_create(runtime, &roles, &reuse) !=
                    LOCALMOTION_STATUS_INVALID_ARGUMENT ||
                reuse != NULL;
        }
    }
    if (first != NULL) {
        (void)localmotion_plan_close(first);
        localmotion_plan_destroy(first);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int shared_runtime_accepts_overlapping_plan_tasks(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *first = NULL;
    LocalMotionPlan *second = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    char first_label[] = "execution_000007.first";
    char second_label[] = "execution_000007.second";
    const LocalMotionTaskDescription first_task = {
        .task_id = 7U,
        .trace_label = first_label,
    };
    const LocalMotionTaskDescription second_task = {
        .task_id = 7U,
        .trace_label = second_label,
    };
    const LocalMotionTaskHandle *first_handle = NULL;
    const LocalMotionTaskHandle *second_handle = NULL;
    LocalMotionBackendStream second_compute = 0U;
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(first, &first_task, &first_handle) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(second, &second_task, &second_handle) !=
            LOCALMOTION_STATUS_OK ||
        first_handle == NULL || second_handle == NULL ||
        first_handle == second_handle ||
        localmotion_task_id(first_handle) != 7U ||
        localmotion_task_id(second_handle) != 7U ||
        strcmp(localmotion_task_trace_label(first_handle), first_label) != 0 ||
        strcmp(localmotion_task_trace_label(second_handle), second_label) != 0 ||
        mock.create_stream(mock.state, &compute) != 0 ||
        mock.create_stream(mock.state, &second_compute) != 0;
    first_label[0] = 'x';
    second_label[0] = 'y';
    if (!failed) {
        failed = strcmp(
                localmotion_task_trace_label(first_handle),
                "execution_000007.first"
            ) != 0 ||
            strcmp(
                localmotion_task_trace_label(second_handle),
                "execution_000007.second"
            ) != 0;
    }
    if (!failed) {
        failed = distinct_task_handles_overlap(
            runtime, first_handle, compute, second_handle, second_compute
        ) != 0;
    }
    if (!failed) {
        failed = same_task_handle_rejects_overlap(
            runtime, first_handle, compute, second_compute
        ) != 0;
    }
    if (!failed) {
        failed = localmotion_runtime_wait_idle(runtime) !=
            LOCALMOTION_STATUS_OK;
    }
    if (first != NULL) {
        failed = localmotion_plan_close(first) != LOCALMOTION_STATUS_OK || failed;
        localmotion_plan_destroy(first);
    }
    if (second != NULL) {
        failed = localmotion_plan_close(second) != LOCALMOTION_STATUS_OK || failed;
        localmotion_plan_destroy(second);
    }
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    if (second_compute != 0U) {
        (void)mock.destroy_stream(mock.state, second_compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int plan_idle_wait_ignores_other_plan_actions(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .fetch_delay_nanoseconds = UINT64_C(200000000),
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *idle_plan = NULL;
    LocalMotionPlan *busy_plan = NULL;
    LocalMotionObjectHandle *object_handle = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    const LocalMotionObjectDescription object = {
        .object_id = 4101U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = 1U,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskHandle *batch = NULL;
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &idle_plan) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &busy_plan) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, object.object_id, &object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            busy_plan, 1U, object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_actions(
            busy_plan, 0U, &fetch, 1U, &batch
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    if (!failed) {
        failed = localmotion_test_run_actions(
                runtime, batch, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_plan_wait_idle(idle_plan) != LOCALMOTION_STATUS_OK ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.queued_actions != 1U ||
            localmotion_plan_wait_idle(busy_plan) != LOCALMOTION_STATUS_OK ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.queued_actions != 0U;
    }
    if (object_handle != NULL) {
        (void)localmotion_object_handle_release(object_handle);
    }
    localmotion_plan_destroy(idle_plan);
    localmotion_plan_destroy(busy_plan);
    if (runtime != NULL) {
        (void)localmotion_unregister_object(runtime, object.object_id);
    }
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int plan_selects_nondefault_pool_pair(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMemoryPoolDescription pools[3] = {
        {
            .pool_id = 0U,
            .kind = LOCALMOTION_POOL_DEVICE,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
        {
            .pool_id = 1U,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
        {
            .pool_id = 2U,
            .kind = LOCALMOTION_POOL_PINNED_HOST,
            .capacity_bytes = 4096U,
            .minimum_alignment = 16U,
        },
    };
    LocalMotionTransferRouteDescription routes[4] = {
        {
            .route_id = 0U,
            .name = "default_fetch",
            .source_pool_id = 1U,
            .destination_pool_id = 0U,
        },
        {
            .route_id = 1U,
            .name = "default_evict",
            .source_pool_id = 0U,
            .destination_pool_id = 1U,
        },
        {
            .route_id = 2U,
            .name = "alternate_fetch",
            .source_pool_id = 2U,
            .destination_pool_id = 0U,
        },
        {
            .route_id = 3U,
            .name = "alternate_evict",
            .source_pool_id = 0U,
            .destination_pool_id = 2U,
        },
    };
    const LocalMotionRuntimeConfig config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .backend = &mock,
        .pools = pools,
        .pool_count = 3U,
        .routes = routes,
        .route_count = 4U,
        .worker_poll_nanoseconds = 1000U,
    };
    const LocalMotionPlanDescription alternate = {
        .execution_pool_id = 0U,
        .spill_pool_id = 2U,
        .fetch_route_id = 2U,
        .evict_route_id = 3U,
    };
    const LocalMotionPlanDescription mismatched = {
        .execution_pool_id = 0U,
        .spill_pool_id = 2U,
        .fetch_route_id = 0U,
        .evict_route_id = 3U,
    };
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *plan = NULL;
    LocalMotionPlan *invalid = NULL;
    LocalMotionObjectHandle *object_handle = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionObjectDescription object = {
        .object_id = 7007U,
        .size_bytes = 64U,
        .initial_pool_id = 2U,
        /* Persistent state keeps its spill copy, which is what lets the copy in
           spill stay authoritative while a copy also sits on the device. */
        .retain_spill_copy = 1U,
        .initially_resident = 1U,
    };
    uint8_t payload[64];
    uint8_t restored[64] = {0};
    for (uint32_t index = 0U; index < sizeof(payload); ++index) {
        payload[index] = (uint8_t)(index * 11U + 5U);
    }
    const LocalMotionRuntimeAction fetch = {
        .object_id = 9U,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = 9U,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskHandle *initial_actions = NULL;
    const uint64_t input = 9U;
    const LocalMotionTaskDescription task = {
        .task_id = 1U,
        .input_object_ids = &input,
        .input_count = 1U,
        .actions = &evict,
        .action_count = 1U,
    };
    const LocalMotionTaskHandle *task_handle = NULL;
    LocalMotionObjectBinding binding = {0};
    LocalMotionAllocation reclaimed = {0};
    int failed = localmotion_runtime_create(&config, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &alternate, &plan) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &mismatched, &invalid) !=
            LOCALMOTION_STATUS_INVALID_ARGUMENT ||
        invalid != NULL ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_write_object(
            runtime, object.object_id, 2U, payload, sizeof(payload)
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, object.object_id, &object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            plan, 9U, object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_actions(
            plan, 0U, &fetch, 1U, &initial_actions
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(plan, &task, &task_handle) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    if (!failed) {
        failed = localmotion_test_run_actions(
                runtime, initial_actions, compute
            ) != LOCALMOTION_STATUS_OK ||
            /* Fetched, so the object is on the device -- and a fetch leaves the
               spill copy current, because it copied out of it. Reading from spill
               is therefore sound, and a checkpoint needs exactly this: the
               authoritative bytes, without giving up residency to get at them. */
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_read_object(
                runtime, object.object_id, 2U, restored, sizeof(restored)
            ) != LOCALMOTION_STATUS_OK ||
            memcmp(restored, payload, sizeof(payload)) != 0 ||
            canary_before_task(
                runtime, task_handle, compute, &binding, 1U
            ) != LOCALMOTION_STATUS_OK ||
            binding.pointer == NULL ||
            memcmp(binding.pointer, payload, sizeof(payload)) != 0 ||
            localmotion_after_task_handle(runtime, task_handle, compute) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_read_object(
                runtime, object.object_id, 2U, restored, sizeof(restored)
            ) != LOCALMOTION_STATUS_OK ||
            memcmp(restored, payload, sizeof(payload)) != 0;
    }
    if (object_handle != NULL) {
        (void)localmotion_object_handle_release(object_handle);
    }
    localmotion_plan_destroy(plan);
    if (runtime != NULL && !failed) {
        failed = localmotion_unregister_object(runtime, object.object_id) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_memory_pool_allocate(
                runtime, 2U, 4096U, 16U, compute, &reclaimed
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_memory_pool_free(
                runtime, 2U, reclaimed.allocation_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) !=
                LOCALMOTION_STATUS_OK;
    } else if (runtime != NULL) {
        (void)localmotion_unregister_object(runtime, object.object_id);
    }
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int plans_bind_local_ids_to_explicit_runtime_objects(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *first = NULL;
    LocalMotionPlan *second = NULL;
    LocalMotionObjectHandle *first_object_handle = NULL;
    LocalMotionObjectHandle *second_object_handle = NULL;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    const LocalMotionObjectDescription first_object = {
        .object_id = 1001U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionObjectDescription second_object = {
        .object_id = 2002U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const uint64_t input = 7U;
    const LocalMotionTaskDescription task = {
        .task_id = 11U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    const LocalMotionTaskHandle *first_task = NULL;
    const LocalMotionTaskHandle *second_task = NULL;
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &first_object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &second_object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, 1001U, &first_object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, 2002U, &second_object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            first, 7U, first_object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            second, 7U, second_object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(first, &task, &first_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(second, &task, &second_task) !=
            LOCALMOTION_STATUS_OK ||
        first_task == NULL || second_task == NULL ||
        localmotion_plan_bind_object(
            first, 7U, second_object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_INVALID_STATE;
    localmotion_object_handle_release(first_object_handle);
    localmotion_object_handle_release(second_object_handle);
    localmotion_plan_destroy(first);
    localmotion_plan_destroy(second);
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int task_publications_resolve_plan_local_objects_once(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *first = NULL;
    LocalMotionPlan *second = NULL;
    LocalMotionObjectHandle *first_object_handle = NULL;
    LocalMotionObjectHandle *second_object_handle = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    const LocalMotionObjectDescription first_object = {
        .object_id = 3101U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
    };
    const LocalMotionObjectDescription second_object = {
        .object_id = 3202U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
    };
    const LocalMotionTaskPublicationDescription publication = {
        .object_id = 5U,
        .kind = LOCALMOTION_TASK_PUBLICATION_BIND,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 17U,
        .publications = &publication,
        .publication_count = 1U,
    };
    const LocalMotionTaskHandle *first_task = NULL;
    const LocalMotionTaskHandle *second_task = NULL;
    LocalMotionAllocation first_allocation = {0};
    LocalMotionAllocation second_allocation = {0};
    LocalMotionObjectBinding first_binding = {0};
    LocalMotionObjectBinding second_binding = {0};
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &first_object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &second_object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, first_object.object_id, &first_object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, second_object.object_id, &second_object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            first, 5U, first_object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            second, 5U, second_object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(first, &task, &first_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_task(second, &task, &second_task) !=
            LOCALMOTION_STATUS_OK ||
        first_task == NULL || second_task == NULL || first_task == second_task ||
        mock.create_stream(mock.state, &compute) != 0;
    if (!failed) {
        failed = canary_before_task(
                runtime, first_task, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_memory_pool_allocate(
                runtime, 0U, 64U, 16U, compute, &first_allocation
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_task_publish_allocation(
                runtime,
                first_task,
                0U,
                first_allocation.pointer,
                &first_binding
            ) != LOCALMOTION_STATUS_OK ||
            first_binding.object_id != first_object.object_id ||
            localmotion_task_publish_allocation(
                runtime,
                first_task,
                1U,
                first_allocation.pointer,
                &first_binding
            ) != LOCALMOTION_STATUS_INVALID_ARGUMENT ||
            localmotion_after_task_handle(runtime, first_task, compute) !=
                LOCALMOTION_STATUS_OK ||
            canary_before_task(
                runtime, second_task, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_memory_pool_allocate(
                runtime, 0U, 64U, 16U, compute, &second_allocation
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_task_publish_allocation(
                runtime,
                second_task,
                0U,
                second_allocation.pointer,
                &second_binding
            ) != LOCALMOTION_STATUS_OK ||
            second_binding.object_id != second_object.object_id ||
            second_binding.object_id == first_binding.object_id ||
            localmotion_after_task_handle(runtime, second_task, compute) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    }
    if (first_object_handle != NULL) {
        (void)localmotion_object_handle_release(first_object_handle);
    }
    if (second_object_handle != NULL) {
        (void)localmotion_object_handle_release(second_object_handle);
    }
    localmotion_plan_destroy(first);
    localmotion_plan_destroy(second);
    if (runtime != NULL) {
        (void)localmotion_unregister_object(runtime, first_object.object_id);
        (void)localmotion_unregister_object(runtime, second_object.object_id);
    }
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int runtime_objects_survive_until_their_final_owner_closes(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *first = NULL;
    LocalMotionPlan *second = NULL;
    LocalMotionObjectHandle *public_reference = NULL;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    const LocalMotionObjectDescription object = {
        .object_id = 9001U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, object.object_id, &public_reference
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            first, 1U, public_reference, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            second, 2U, public_reference, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(runtime, object.object_id) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            runtime, object.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK;
    if (!failed) {
        failed = localmotion_object_release_generation(
                public_reference, snapshot.generation + 1U
            ) != LOCALMOTION_STATUS_INVALID_STATE ||
            localmotion_object_release_generation(
                public_reference, snapshot.generation
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_object_snapshot(
                runtime, object.object_id, &snapshot
            ) != LOCALMOTION_STATUS_OK ||
            snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.spill.allocated_bytes != 0U;
    }
    if (!failed) {
        localmotion_plan_destroy(first);
        first = NULL;
        failed = localmotion_object_snapshot(
                runtime, object.object_id, &snapshot
            ) != LOCALMOTION_STATUS_OK;
    }
    if (!failed) {
        localmotion_plan_destroy(second);
        second = NULL;
        failed = localmotion_object_snapshot(
                runtime, object.object_id, &snapshot
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_object_handle_release(public_reference) !=
                LOCALMOTION_STATUS_OK;
        public_reference = NULL;
    }
    if (!failed) {
        failed = localmotion_object_snapshot(
                runtime, object.object_id, &snapshot
            ) != LOCALMOTION_STATUS_INVALID_STATE ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.registered_objects != 0U ||
            statistics.spill.allocated_bytes != 0U;
    }
    if (public_reference != NULL) {
        (void)localmotion_object_handle_release(public_reference);
    }
    localmotion_plan_destroy(first);
    localmotion_plan_destroy(second);
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

/* An acquisition is not a task: it binds already-fetched objects, once per
   distinct object however often it is named, and hands one to the caller only
   at the generation it saw. */
static int acquisitions_bind_objects_outside_a_task(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 16U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    LocalMotionPlan *plan = NULL;
    LocalMotionObjectHandle *object_handle = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    const LocalMotionObjectDescription object = {
        .object_id = 3003U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = 9U,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const uint64_t requested_objects[2] = {9U, 9U};
    const LocalMotionTaskHandle *batch = NULL;
    const LocalMotionObjectAcquisitionHandle *acquisition = NULL;
    LocalMotionObjectBinding bindings[2] = {{0}};
    LocalMotionAllocation caller_allocation = {0};
    int failed = localmotion_runtime_create(&topology.runtime, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_object_handle_acquire(
            runtime, object.object_id, &object_handle
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &plan) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_bind_object(
            plan, 9U, object_handle, LOCALMOTION_OBJECT_CAUSAL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_actions(
            plan, 77U, &fetch, 1U, &batch
        ) != LOCALMOTION_STATUS_OK ||
        batch == NULL ||
        localmotion_plan_admit_object_acquisition(
            plan, requested_objects, 2U, &acquisition
        ) != LOCALMOTION_STATUS_OK ||
        acquisition == NULL ||
        mock.create_stream(mock.state, &compute) != 0;
    if (!failed) {
        failed = localmotion_test_run_actions(
                runtime, batch, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_acquire_objects_handle(
                runtime, acquisition, compute, bindings, 2U
            ) != LOCALMOTION_STATUS_OK ||
            bindings[0].object_id != object.object_id ||
            bindings[0].pointer == NULL ||
            bindings[0].pointer != bindings[1].pointer ||
            bindings[0].generation != bindings[1].generation ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_transfer_acquired_object_to_caller(
                runtime,
                acquisition,
                0U,
                compute,
                bindings[0].pointer,
                bindings[0].generation + 1U,
                bindings[0].allocation_id,
                &caller_allocation
            ) != LOCALMOTION_STATUS_INVALID_STATE ||
            localmotion_transfer_acquired_object_to_caller(
                runtime,
                acquisition,
                0U,
                compute,
                bindings[0].pointer,
                bindings[0].generation,
                bindings[0].allocation_id,
                &caller_allocation
            ) != LOCALMOTION_STATUS_OK ||
            caller_allocation.pointer != bindings[0].pointer ||
            localmotion_memory_pool_free(
                runtime,
                caller_allocation.pool_id,
                caller_allocation.allocation_id,
                compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    }
    if (object_handle != NULL) {
        (void)localmotion_object_handle_release(object_handle);
    }
    localmotion_plan_destroy(plan);
    if (runtime != NULL) {
        (void)localmotion_unregister_object(runtime, object.object_id);
    }
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

int main(void) {
    if (runtime_accepts_generic_and_sparse_topologies() != 0) {
        fprintf(stderr, "runtime plan canary failed: generic topology\n");
        return EXIT_FAILURE;
    }
    if (plan_ids_name_one_plan_for_the_life_of_the_runtime() != 0) {
        fprintf(stderr, "runtime plan canary failed: plan ids\n");
        return EXIT_FAILURE;
    }
    if (shared_runtime_accepts_overlapping_plan_tasks() != 0) {
        fprintf(stderr, "runtime plan canary failed: shared runtime\n");
        return EXIT_FAILURE;
    }
    if (plan_idle_wait_ignores_other_plan_actions() != 0) {
        fprintf(stderr, "runtime plan canary failed: plan-local idle\n");
        return EXIT_FAILURE;
    }
    if (plan_selects_nondefault_pool_pair() != 0) {
        fprintf(stderr, "runtime plan canary failed: alternate pool pair\n");
        return EXIT_FAILURE;
    }
    if (plans_bind_local_ids_to_explicit_runtime_objects() != 0) {
        fprintf(stderr, "runtime plan canary failed: object bindings\n");
        return EXIT_FAILURE;
    }
    if (task_publications_resolve_plan_local_objects_once() != 0) {
        fprintf(stderr, "runtime plan canary failed: task publications\n");
        return EXIT_FAILURE;
    }
    if (runtime_objects_survive_until_their_final_owner_closes() != 0) {
        fprintf(stderr, "runtime plan canary failed: object ownership\n");
        return EXIT_FAILURE;
    }
    if (acquisitions_bind_objects_outside_a_task() != 0) {
        fprintf(stderr, "runtime plan canary failed: acquisitions\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
