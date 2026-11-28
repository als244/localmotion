#include "internal.h"

#include <stdint.h>

static void latch_failure(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes,
    uint64_t task_live_requested_bytes,
    uint64_t task_live_charged_bytes,
    uint64_t task_live_requested_limit_bytes,
    uint64_t task_live_charged_limit_bytes,
    uint64_t task_maximum_requested_allocation_bytes,
    uint64_t task_maximum_charged_allocation_bytes,
    const LocalMotionTaskAllocationMismatch *allocation_mismatch
) {
    pthread_mutex_lock(&runtime->failure_lock);
    if (atomic_load_explicit(
            &runtime->failure_status, memory_order_acquire
        ) != LOCALMOTION_STATUS_OK) {
        pthread_mutex_unlock(&runtime->failure_lock);
        return;
    }
    runtime->failure = (LocalMotionRuntimeFailure){
        .status = (uint32_t)status,
        .reason = (uint32_t)reason,
        .pool_id = pool == NULL ? UINT32_MAX : pool->pool_id,
        .task_id = task_id,
        .object_id = object_id,
        .allocation_id = allocation_id,
        .requested_bytes = requested_bytes,
        .free_bytes = pool == NULL ? 0U : atomic_load_explicit(
            &pool->free_bytes_snapshot, memory_order_acquire
        ),
        .largest_free_range_bytes = pool == NULL ? 0U : atomic_load_explicit(
            &pool->largest_free_bytes_snapshot, memory_order_acquire
        ),
        .task_live_requested_bytes = task_live_requested_bytes,
        .task_live_charged_bytes = task_live_charged_bytes,
        .task_live_requested_limit_bytes = task_live_requested_limit_bytes,
        .task_live_charged_limit_bytes = task_live_charged_limit_bytes,
        .task_maximum_requested_allocation_bytes =
            task_maximum_requested_allocation_bytes,
        .task_maximum_charged_allocation_bytes =
            task_maximum_charged_allocation_bytes,
        .task_allocation_operation_index = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->operation_index,
        .task_allocation_expected_ordinal = allocation_mismatch == NULL
            ? LOCALMOTION_RUNTIME_NO_ID : allocation_mismatch->expected_ordinal,
        .task_allocation_actual_ordinal = allocation_mismatch == NULL
            ? LOCALMOTION_RUNTIME_NO_ID : allocation_mismatch->actual_ordinal,
        .task_allocation_expected_requested_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->expected_requested_bytes,
        .task_allocation_actual_requested_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->actual_requested_bytes,
        .task_allocation_expected_charged_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->expected_charged_bytes,
        .task_allocation_actual_charged_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->actual_charged_bytes,
        .task_allocation_expected_alignment_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->expected_alignment_bytes,
        .task_allocation_actual_alignment_bytes = allocation_mismatch == NULL
            ? 0U : allocation_mismatch->actual_alignment_bytes,
        .task_allocation_expected_operation = allocation_mismatch == NULL
            ? UINT8_MAX : allocation_mismatch->expected_operation,
        .task_allocation_actual_operation = allocation_mismatch == NULL
            ? UINT8_MAX : allocation_mismatch->actual_operation,
    };
    atomic_store_explicit(
        &runtime->failure_status, (uint32_t)status, memory_order_release
    );
    pthread_mutex_unlock(&runtime->failure_lock);
    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_FAILURE_LATCHED,
        task_id,
        object_id,
        allocation_id,
        requested_bytes,
        (uint64_t)status,
        runtime->failure.free_bytes
    );
    localmotion_idle_notify(runtime);
}

void localmotion_latch_failure_locked(
    LocalMotionRuntime *runtime,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
) {
    latch_failure(
        runtime,
        localmotion_current_allocation_pool(runtime),
        status,
        reason,
        localmotion_current_task_id(runtime),
        object_id,
        allocation_id,
        requested_bytes,
        0U,
        0U,
        0U,
        0U,
        0U,
        0U,
        NULL
    );
}

/*
 * The lane contract's way back in, declared in lane.h.
 *
 * It existed as a promise before it existed as a function: `lane.h` said a
 * lane latches its own failures and `create` took a runtime so that it could,
 * but nothing was exported to do it. The first lane with a thread of its own
 * is what found that.
 *
 * No task and no pool, deliberately. Those come from thread-locals a lane's
 * thread does not have, and reporting whatever the dispatching thread was
 * doing would attribute the failure to unrelated work.
 */
void localmotion_lane_latch_failure(
    LocalMotionRuntime *runtime,
    LocalMotionStatus status,
    LocalMotionFailureReason reason
) {
    if (runtime == NULL) {
        return;
    }
    localmotion_latch_failure_locked(
        runtime, status, reason, LOCALMOTION_RUNTIME_NO_ID,
        LOCALMOTION_RUNTIME_NO_ID, 0U
    );
}

void localmotion_latch_pool_failure_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
) {
    latch_failure(
        runtime,
        pool,
        status,
        reason,
        localmotion_current_task_id(runtime),
        object_id,
        allocation_id,
        requested_bytes,
        0U,
        0U,
        0U,
        0U,
        0U,
        0U,
        NULL
    );
}

void localmotion_latch_task_failure(
    LocalMotionRuntime *runtime,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
) {
    localmotion_latch_task_pool_failure(
        runtime,
        localmotion_current_allocation_pool(runtime),
        status,
        reason,
        task_id,
        object_id,
        allocation_id,
        requested_bytes
    );
}

void localmotion_latch_task_pool_failure(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
) {
    latch_failure(
        runtime,
        pool,
        status,
        reason,
        task_id,
        object_id,
        allocation_id,
        requested_bytes,
        0U,
        0U,
        0U,
        0U,
        0U,
        0U,
        NULL
    );
}

void localmotion_latch_task_envelope_failure(
    LocalMotionRuntime *runtime,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t live_requested_bytes,
    uint64_t live_charged_bytes,
    uint64_t live_requested_limit_bytes,
    uint64_t live_charged_limit_bytes,
    uint64_t maximum_requested_allocation_bytes,
    uint64_t maximum_charged_allocation_bytes
) {
    latch_failure(
        runtime,
        localmotion_current_allocation_pool(runtime),
        LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED,
        LOCALMOTION_FAILURE_REASON_UNSPECIFIED,
        localmotion_current_task_id(runtime),
        LOCALMOTION_RUNTIME_NO_ID,
        LOCALMOTION_RUNTIME_NO_ID,
        requested_bytes,
        live_requested_bytes,
        live_charged_bytes,
        live_requested_limit_bytes,
        live_charged_limit_bytes,
        maximum_requested_allocation_bytes,
        maximum_charged_allocation_bytes,
        NULL
    );
    (void)charged_bytes;
}

void localmotion_latch_task_allocation_contract_failure(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskAllocationMismatch *mismatch
) {
    if (runtime == NULL || mismatch == NULL) {
        return;
    }
    latch_failure(
        runtime,
        localmotion_current_allocation_pool(runtime),
        LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH,
        LOCALMOTION_FAILURE_REASON_UNSPECIFIED,
        localmotion_current_task_id(runtime),
        LOCALMOTION_RUNTIME_NO_ID,
        LOCALMOTION_RUNTIME_NO_ID,
        mismatch->actual_requested_bytes,
        0U,
        0U,
        0U,
        0U,
        0U,
        0U,
        mismatch
    );
}

LocalMotionStatus localmotion_failure_status(
    const LocalMotionRuntime *runtime
) {
    return (LocalMotionStatus)atomic_load_explicit(
        &runtime->failure_status, memory_order_acquire
    );
}

LocalMotionStatus localmotion_current_status_locked(
    LocalMotionRuntime *runtime
) {
    if (atomic_load_explicit(&runtime->closed, memory_order_acquire) != 0U ||
        atomic_load_explicit(&runtime->closing, memory_order_acquire) != 0U) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    const LocalMotionStatus failure = localmotion_failure_status(runtime);
    if (failure != LOCALMOTION_STATUS_OK) {
        return failure;
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_runtime_failure(
    LocalMotionRuntime *runtime,
    LocalMotionRuntimeFailure *failure
) {
    if (runtime == NULL || failure == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->failure_lock);
    *failure = runtime->failure;
    failure->status = (uint32_t)localmotion_failure_status(runtime);
    pthread_mutex_unlock(&runtime->failure_lock);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_runtime_recover_no_progress(
    LocalMotionRuntime *runtime
) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->failure_lock);
    const uint32_t failure_pool_id = runtime->failure.pool_id;
    pthread_mutex_unlock(&runtime->failure_lock);
    LocalMotionMemoryPool *pool = localmotion_runtime_pool(
        runtime, failure_pool_id
    );
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    localmotion_memory_pool_lock_foreground(pool);
    pthread_mutex_lock(&runtime->failure_lock);
    const LocalMotionStatus failure = localmotion_failure_status(runtime);
    LocalMotionStatus status = failure;
    if (failure == LOCALMOTION_STATUS_OK) {
        status = LOCALMOTION_STATUS_OK;
    } else if (failure != LOCALMOTION_STATUS_NO_PROGRESS) {
        status = failure;
    } else if (pool->blocked_allocators != 0U) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    } else {
        /*
         * Never clear the latch while a logically freed execution lease has
         * no published retirement record. A fence without a queued record is
         * not a progress source either. The task boundary or abort path must
         * publish the complete causal retirement before recovery.
         */
        for (const LocalMotionMemoryLease *allocation =
                 pool->active_leases;
             allocation != NULL; allocation = allocation->active_next) {
            if (allocation->logical_freed && allocation->pointer != NULL &&
                !allocation->retirement_preparing &&
                allocation->retirement_enqueued_generation !=
                    allocation->generation) {
                status = LOCALMOTION_STATUS_INVALID_STATE;
                break;
            }
        }
    }
    if (status == LOCALMOTION_STATUS_NO_PROGRESS) {
        runtime->failure = (LocalMotionRuntimeFailure){
            .status = LOCALMOTION_STATUS_OK,
            .pool_id = UINT32_MAX,
            .task_id = LOCALMOTION_RUNTIME_NO_ID,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .allocation_id = LOCALMOTION_RUNTIME_NO_ID,
        };
        atomic_store_explicit(
            &runtime->failure_status,
            LOCALMOTION_STATUS_OK,
            memory_order_release
        );
        status = LOCALMOTION_STATUS_OK;
    }
    pthread_mutex_unlock(&runtime->failure_lock);
    localmotion_memory_pool_unlock_foreground(pool);
    if (status == LOCALMOTION_STATUS_OK) {
        localmotion_idle_notify(runtime);
        localmotion_notify_worker(runtime);
    }
    return status;
}
