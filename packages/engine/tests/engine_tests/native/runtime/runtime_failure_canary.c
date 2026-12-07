#define _GNU_SOURCE

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include "runtime_test.h"

typedef struct WaitingAllocation {
    LocalMotionRuntime *runtime;
    LocalMotionBackendStream stream;
    LocalMotionStatus status;
} WaitingAllocation;

static void *allocate_while_pending(void *pointer) {
    WaitingAllocation *waiting = pointer;
    LocalMotionAllocation allocation = {0};
    waiting->status = localmotion_memory_pool_allocate(waiting->runtime, 0U, 128U, 1U, waiting->stream, &allocation
    );
    return NULL;
}

static int impossible_oom(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation full = {0};
    LocalMotionAllocation impossible = {0};
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 128U, 1U, 1U, 0U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_memory_pool_allocate(runtime, 0U, 128U, 1U, stream, &full) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 1U, 1U, stream, &impossible) !=
            LOCALMOTION_STATUS_NO_PROGRESS) {
        result = -1;
    }
    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_NO_PROGRESS ||
        failure.requested_bytes != 1U || failure.free_bytes != 0U ||
        failure.largest_free_range_bytes != 0U) {
        result = -1;
    }
    if (localmotion_runtime_recover_no_progress(runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, full.allocation_id, stream) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 1U, 1U, stream, &impossible) !=
            LOCALMOTION_STATUS_OK) {
        result = -1;
    }
    localmotion_test_destroy_runtime(runtime);
    (void)mock.destroy_stream(mock.state, stream);
    localmotion_backend_destroy(&mock);
    return result;
}

static int worker_failure(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .event_delay_nanoseconds = 1000000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionBackendStream other_stream = 0U;
    LocalMotionAllocation allocation = {0};
    if (localmotion_test_create_runtime(&mock, 128U, 1U, 1U, 10000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        mock.create_stream(mock.state, &other_stream) != 0 ||
        localmotion_memory_pool_allocate(runtime, 0U, 128U, 1U, stream, &allocation) !=
            LOCALMOTION_STATUS_OK) {
        return -1;
    }
    if (localmotion_memory_pool_record_stream(runtime, 0U, allocation.allocation_id, other_stream
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, allocation.allocation_id, stream) !=
            LOCALMOTION_STATUS_OK) {
        return -1;
    }
    WaitingAllocation waiting = {
        .runtime = runtime,
        .stream = stream,
        .status = LOCALMOTION_STATUS_INVALID_STATE,
    };
    pthread_t waiter;
    if (pthread_create(&waiter, NULL, allocate_while_pending, &waiting) != 0) {
        return -1;
    }
    LocalMotionTestStatistics statistics = {0};
    for (uint32_t attempt = 0U; attempt < 1000U; ++attempt) {
        if (localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK) {
            return -1;
        }
        if (statistics.execution.blocked_allocators == 1U) {
            break;
        }
        const struct timespec delay = {.tv_nsec = 1000000L};
        (void)nanosleep(&delay, NULL);
    }
    if (statistics.execution.blocked_allocators != 1U) {
        return -1;
    }
    localmotion_mock_fail_next_operation(&mock);
    if (pthread_join(waiter, NULL) != 0 ||
        waiting.status != LOCALMOTION_STATUS_BACKEND_FAILURE) {
        return -1;
    }
    LocalMotionStatus wait_status = localmotion_runtime_wait_idle(runtime);
    LocalMotionRuntimeFailure failure = {0};
    int result = 0;
    if (wait_status != LOCALMOTION_STATUS_BACKEND_FAILURE ||
        localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_BACKEND_FAILURE ||
        failure.allocation_id != allocation.allocation_id) {
        result = -1;
    }
    localmotion_test_destroy_runtime(runtime);
    (void)mock.destroy_stream(mock.state, stream);
    (void)mock.destroy_stream(mock.state, other_stream);
    localmotion_backend_destroy(&mock);
    return result;
}

static int worker_submission_failure_reaches_dispatcher(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .event_delay_nanoseconds = 1000000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    const LocalMotionObjectDescription object = {
        .object_id = 19U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription trigger = {
        .task_id = 90U,
        .actions = &fetch,
        .action_count = 1U,
    };
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &trigger) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, trigger.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }

    localmotion_mock_fail_next_operation(&mock);
    const LocalMotionStatus submission_status =
        localmotion_test_after_task(runtime, trigger.task_id, stream);
    LocalMotionRuntimeFailure failure = {0};
    if (submission_status != LOCALMOTION_STATUS_BACKEND_FAILURE ||
        localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_BACKEND_FAILURE) {
        result = -1;
    }

done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

static int fragmented_oom(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation blocks[4] = {{0}};
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 128U, 1U, 1U, 10000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0) {
        result = -1;
        goto done;
    }
    for (uint32_t index = 0U; index < 4U; ++index) {
        if (localmotion_memory_pool_allocate(runtime, 0U, 32U, 1U, stream, &blocks[index]) !=
            LOCALMOTION_STATUS_OK) {
            result = -1;
            goto done;
        }
    }
    if (localmotion_memory_pool_free(runtime, 0U, blocks[0].allocation_id, stream) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, blocks[2].allocation_id, stream) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    LocalMotionTestStatistics statistics = {0};
    LocalMotionAllocation impossible = {0};
    if (localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.free_bytes != 64U ||
        statistics.execution.largest_free_range_bytes != 32U ||
        statistics.execution.external_fragmentation_bytes != 32U ||
        localmotion_memory_pool_allocate(runtime, 0U, 48U, 1U, stream, &impossible) !=
            LOCALMOTION_STATUS_NO_PROGRESS) {
        result = -1;
    }
    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_NO_PROGRESS ||
        failure.requested_bytes != 48U || failure.free_bytes != 64U ||
        failure.largest_free_range_bytes != 32U) {
        result = -1;
    }

done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

static int failed_task_retirement_recovery(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionBackendSignals signals = 0U;
    uint64_t *gate = NULL;
    LocalMotionAllocation live = {0};
    LocalMotionAllocation impossible = {0};
    LocalMotionAllocation recovered = {0};
    const LocalMotionTaskDescription task = {.task_id = 41U};
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 128U, 1U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        mock.allocate_signals(mock.state, 1U, &signals, &gate) != 0 ||
        mock.wait_value(mock.state, stream, signals, 0U, 1U) != 0 ||
        localmotion_test_admit_task(runtime, &task) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, task.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 128U, 1U, stream, &live) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 1U, 1U, stream, &impossible) !=
            LOCALMOTION_STATUS_NO_PROGRESS ||
        localmotion_memory_pool_free(runtime, 0U, live.allocation_id, stream) !=
            LOCALMOTION_STATUS_NO_PROGRESS) {
        result = -1;
        goto done;
    }
    LocalMotionTestStatistics statistics = {0};
    if (localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.pending_retirements != 1U ||
        statistics.runtime.retirement_records_unfenced != 1U ||
        localmotion_runtime_recover_no_progress(runtime) !=
            LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_test_after_task(
            runtime, task.task_id, stream
        ) != LOCALMOTION_STATUS_NO_PROGRESS ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.pending_retirements != 1U ||
        statistics.runtime.retirement_records_fenced != 1U ||
        statistics.runtime.retirement_records_unfenced != 0U) {
        result = -1;
        goto done;
    }
    /* Keep completion blocked until the fenced record has been inspected.
       With an immediately completed mock event, the worker can retire it
       before statistics are read. This checks the state, not thread timing. */
    __atomic_store_n(gate, 1U, __ATOMIC_RELEASE);
    if (localmotion_runtime_recover_no_progress(runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.pending_retirements != 0U ||
        statistics.execution.allocated_bytes != 0U ||
        localmotion_memory_pool_allocate(runtime, 0U, 1U, 1U, stream, &recovered) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, recovered.allocation_id, stream) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK) {
        result = -1;
    }

done:
    if (gate != NULL) {
        __atomic_store_n(gate, 1U, __ATOMIC_RELEASE);
    }
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    if (signals != 0U) {
        (void)mock.free_signals(mock.state, signals);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

static int failed_fetch_reports_trigger_reservation_oom(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation temporary = {0};
    const LocalMotionObjectDescription object = {
        .object_id = 7U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 81U,
        .actions = &fetch,
        .action_count = 1U,
        .maximum_requested_allocation_bytes = 128U,
        .maximum_charged_allocation_bytes = 128U,
        .live_requested_allocation_limit_bytes = 128U,
        .live_charged_allocation_limit_bytes = 128U,
    };
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &execution) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, execution.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 128U, 1U, stream, &temporary) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, execution.task_id, stream) !=
            LOCALMOTION_STATUS_NO_PROGRESS) {
        result = -1;
        goto done;
    }

    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(runtime, &failure) !=
        LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    const LocalMotionStatus free_status = localmotion_memory_pool_free(runtime, 0U, temporary.allocation_id, stream
    );
    if (failure.status != LOCALMOTION_STATUS_NO_PROGRESS ||
        failure.task_id != execution.task_id ||
        failure.object_id != object.object_id ||
        failure.requested_bytes != object.size_bytes ||
        free_status != LOCALMOTION_STATUS_NO_PROGRESS) {
        fprintf(
            stderr,
            "failed fetch recovery: status=%u task=%llu object=%llu bytes=%llu free_status=%u\n",
            (unsigned)failure.status,
            (unsigned long long)failure.task_id,
            (unsigned long long)failure.object_id,
            (unsigned long long)failure.requested_bytes,
            (unsigned)free_status
        );
        result = -1;
    }

done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

static void transfer_context_noop(void *context) {
    (void)context;
}

static int unexpected_transfer(
    void *context,
    const LocalMotionBackend *backend,
    LocalMotionBackendStream stream,
    uint8_t fetch,
    void *destination,
    const void *source,
    LocalMotionTransferCopy copy,
    void *copy_context
) {
    if (context != NULL) {
        const atomic_int *release = context;
        while (!atomic_load_explicit(release, memory_order_acquire)) {
            nanosleep(&(struct timespec){.tv_nsec = 100000L}, NULL);
        }
    }
    (void)backend;
    (void)stream;
    (void)fetch;
    (void)copy; (void)copy_context;
    (void)destination;
    (void)source;
    return -1;
}

static int failed_prefetch_reaches_its_consumer(void) {
    LocalMotionBackend mock = {0};
    if (localmotion_mock_backend_create(&(LocalMotionMockBackendConfig){0}, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    atomic_int release = 0;
    const LocalMotionObjectTransfer transfer = {
        .context = &release, .spill_size_bytes = 32U,
        .retain = transfer_context_noop, .release = transfer_context_noop,
        .enqueue = unexpected_transfer,
    };
    const LocalMotionObjectDescription object = {
        .object_id = 19U, .size_bytes = 32U, .initial_pool_id = 1U,
        .initially_resident = 1U, .transfer = &transfer,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id, .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription consumer = {
        .task_id = 2U, .input_object_ids = &object.object_id, .input_count = 1U,
    };
    int failed = localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_register_object(runtime, &object) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &consumer) != LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(runtime, 1U, stream, &fetch, 1U) != LOCALMOTION_STATUS_OK;

    /* The producer returned before the worker was allowed to fail the copy. */
    atomic_store_explicit(&release, 1, memory_order_release);
    LocalMotionObjectBinding binding = {0};
    LocalMotionRuntimeFailure failure = {0};
    failed = failed || localmotion_test_before_task(
            runtime, consumer.task_id, stream, &binding, 1U
        ) != LOCALMOTION_STATUS_BACKEND_FAILURE ||
        localmotion_runtime_failure(runtime, &failure) != LOCALMOTION_STATUS_OK ||
        failure.object_id != object.object_id;
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) mock.destroy_stream(mock.state, stream);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int failed_evict_reports_destination_pool(uint64_t spill_bytes) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation allocation = {0};
    const LocalMotionObjectTransfer transfer = {
        .spill_size_bytes = spill_bytes,
        .retain = transfer_context_noop,
        .release = transfer_context_noop,
        .enqueue = unexpected_transfer,
    };
    const LocalMotionObjectDescription object = {
        .object_id = 8U,
        .size_bytes = 32U,
        .transfer = spill_bytes == 32U ? NULL : &transfer,
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 82U,
        .actions = &evict,
        .action_count = 1U,
    };
    int result = 0;
    if (localmotion_test_create_runtime(
            &mock, 128U, spill_bytes / 2U, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_register_object(runtime, &object) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(
            runtime, 0U, object.size_bytes, 1U, stream, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            runtime, object.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &task) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, task.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, task.task_id, stream) !=
            LOCALMOTION_STATUS_NO_PROGRESS) {
        result = -1;
        goto done;
    }
    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(runtime, &failure) != LOCALMOTION_STATUS_OK ||
        failure.pool_id != 1U || failure.task_id != task.task_id ||
        failure.object_id != object.object_id ||
        failure.requested_bytes != spill_bytes ||
        failure.free_bytes != spill_bytes / 2U ||
        failure.largest_free_range_bytes != spill_bytes / 2U) {
        fprintf(stderr, "eviction destination: pool=%u requested=%llu free=%llu\n",
                failure.pool_id, (unsigned long long)failure.requested_bytes,
                (unsigned long long)failure.free_bytes);
        result = -1;
    }
done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

/*
 * A failure latched by anything - including the worker thread - stops the
 * runtime. The next task must not start on it, and must hear the reason.
 */
static int a_latched_failure_refuses_the_next_task(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation allocation = {0};
    const LocalMotionTaskDescription task = {.task_id = 71U};
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 256U, 128U, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_test_admit_task(runtime, &task) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(
            runtime, 0U, 64U, 1U, stream, &allocation
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }

    /* Freeing records a completion event; refusing that latches the runtime. */
    localmotion_mock_fail_next_operation(&mock);
    if (localmotion_memory_pool_free(
            runtime, 0U, allocation.allocation_id, stream
        ) != LOCALMOTION_STATUS_BACKEND_FAILURE) {
        result = -1;
        goto done;
    }

    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_BACKEND_FAILURE ||
        failure.reason == LOCALMOTION_FAILURE_REASON_UNSPECIFIED) {
        result = -1;
        goto done;
    }

    /* The task itself is healthy; the runtime is not, so it never starts. */
    if (localmotion_test_before_task(
            runtime, task.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_BACKEND_FAILURE) {
        result = -1;
    }

done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

/*
 * A task boundary whose own work succeeds still reports a failure latched
 * while it ran, because cleanup has to happen either way and the caller has to
 * hear about it.
 */
static int after_task_reports_a_failure_latched_while_it_ran(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream stream = 0U;
    LocalMotionAllocation allocation = {0};
    const LocalMotionTaskDescription task = {.task_id = 72U};
    int result = 0;
    if (localmotion_test_create_runtime(&mock, 256U, 128U, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &stream) != 0 ||
        localmotion_test_admit_task(runtime, &task) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, task.task_id, stream, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(
            runtime, 0U, 64U, 1U, stream, &allocation
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }

    /* A dispatcher that ignores this status still learns at the boundary. */
    localmotion_mock_fail_next_operation(&mock);
    (void)localmotion_memory_pool_free(
        runtime, 0U, allocation.allocation_id, stream
    );
    if (localmotion_test_after_task(runtime, task.task_id, stream) ==
        LOCALMOTION_STATUS_OK) {
        result = -1;
    }

done:
    localmotion_test_destroy_runtime(runtime);
    if (stream != 0U) {
        (void)mock.destroy_stream(mock.state, stream);
    }
    localmotion_backend_destroy(&mock);
    return result;
}

int main(void) {
#define REQUIRE_FAILURE_CANARY(call)                                        \
    do {                                                                    \
        if ((call) != 0) {                                                  \
            fprintf(stderr, "runtime failure canary failed: %s\n", #call); \
            return EXIT_FAILURE;                                            \
        }                                                                   \
    } while (0)
    REQUIRE_FAILURE_CANARY(impossible_oom());
    REQUIRE_FAILURE_CANARY(fragmented_oom());
    REQUIRE_FAILURE_CANARY(worker_failure());
    REQUIRE_FAILURE_CANARY(worker_submission_failure_reaches_dispatcher());
    REQUIRE_FAILURE_CANARY(failed_prefetch_reaches_its_consumer());
    REQUIRE_FAILURE_CANARY(failed_task_retirement_recovery());
    REQUIRE_FAILURE_CANARY(failed_fetch_reports_trigger_reservation_oom());
    REQUIRE_FAILURE_CANARY(failed_evict_reports_destination_pool(32U));
    REQUIRE_FAILURE_CANARY(failed_evict_reports_destination_pool(8U));
    REQUIRE_FAILURE_CANARY(a_latched_failure_refuses_the_next_task());
    REQUIRE_FAILURE_CANARY(after_task_reports_a_failure_latched_while_it_ran());
    return EXIT_SUCCESS;
}
