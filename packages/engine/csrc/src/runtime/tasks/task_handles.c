/* The handle a caller holds across one task, and its boundaries. */
#include "../internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

LocalMotionStatus localmotion_before_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream,
    const LocalMotionObjectBinding **bindings,
    uint32_t *binding_count
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL ||
        record->plan_owner == NULL || record->plan_owner->runtime != runtime) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (bindings == NULL || binding_count == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *bindings = NULL;
    *binding_count = 0U;
    if (localmotion_claim_task_invocation(record) != 0) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }

    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_BEFORE_TASK,
        record->task_id,
        LOCALMOTION_RUNTIME_NO_ID,
        LOCALMOTION_RUNTIME_NO_ID,
        0U,
        record->input_count,
        atomic_load_explicit(&runtime->actions.count, memory_order_acquire)
    );
    LocalMotionStatus status = localmotion_fixed_layout_insert_dependency_waits(
        record->plan_owner, LOCALMOTION_FIXED_TASK_START, record->task_id,
        LOCALMOTION_RUNTIME_NO_ID,
        atomic_load_explicit(&record->invocation_count, memory_order_acquire) + 1U,
        compute_stream
    );
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_acquire_object_bindings(
            runtime,
            record->plan_owner,
            record->task_id,
            record->unique_inputs,
            record->unique_input_count,
            record->input_unique_indices,
            record->unique_first_positions,
            record->input_count,
            compute_stream,
            record->input_bindings,
            record->input_count
        );
    }
    if (status == LOCALMOTION_STATUS_OK &&
        localmotion_enter_claimed_task_scope(runtime, record) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_release_task_invocation(record);
        return status;
    }
    *bindings = record->input_bindings;
    *binding_count = record->input_count;
    return status;
}

LocalMotionStatus localmotion_wait_task_allocations_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL ||
        record->plan_owner == NULL || record->plan_owner->runtime != runtime) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    /*
     * Every allocation this task will make reuses a range the plan already
     * assigned it.  Resolving those here, while the boundary still owns the
     * interval, keeps the wait out of the task's own compute span.  The
     * allocator keeps its call, which then finds the dependency published.
     */
    return localmotion_fixed_layout_wait_for_task_allocations(
        record->plan_owner,
        record->task_id,
        localmotion_current_task_invocation(runtime),
        compute_stream
    );
}

LocalMotionStatus localmotion_after_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL ||
        record->plan_owner == NULL || record->plan_owner->runtime != runtime) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    return localmotion_after_task_record(runtime, record, compute_stream);
}
