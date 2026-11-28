#include "../internal.h"

LocalMotionStatus localmotion_allocation_scope_begin(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t plan_id,
    uint64_t scope_id
) {
    LocalMotionMemoryPool *pool = localmotion_runtime_pool(runtime, pool_id);
    /* A scope must name its plan. Allowing it not to would leave allocations
     * made here attributable to nothing, which is the case this id exists to
     * remove. */
    if (pool == NULL || plan_id == 0U ||
        scope_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    const LocalMotionStatus status =
        localmotion_failure_status(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    /*
     * The id must be one this runtime issued. It need not name a plan that
     * exists: a standalone measurement creates none. What matters for
     * attribution is that the id came from the minter, so it is unique for the
     * life of the runtime and cannot collide with another plan's.
     */
    if (plan_id >=
        atomic_load_explicit(&runtime->next_plan_id, memory_order_acquire)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    return localmotion_enter_allocation_scope(
               runtime, pool, plan_id, scope_id
           ) == 0
        ? LOCALMOTION_STATUS_OK
        : LOCALMOTION_STATUS_INVALID_STATE;
}

LocalMotionStatus localmotion_allocation_scope_end(
    LocalMotionRuntime *runtime,
    uint64_t scope_id,
    LocalMotionBackendStream stream
) {
    if (runtime == NULL || scope_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (localmotion_current_task_id(runtime) != scope_id ||
        localmotion_current_plan(runtime) != NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }

    LocalMotionStatus status = localmotion_failure_status(runtime);
    LocalMotionMemoryPool *pool = localmotion_current_allocation_pool(runtime);
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    const LocalMotionStatus retirement_status =
        localmotion_publish_task_retirement_event(
            runtime, scope_id, stream
        );
    if (retirement_status != LOCALMOTION_STATUS_OK) {
        localmotion_latch_task_failure(
            runtime,
            retirement_status,
            LOCALMOTION_FAILURE_REASON_RETIREMENT_PUBLICATION_REJECTED,
            scope_id,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            0U
        );
        if (status == LOCALMOTION_STATUS_OK) {
            status = retirement_status;
        }
    }
    localmotion_leave_task_scope(runtime);
    return status;
}

void localmotion_allocation_scope_abort(LocalMotionRuntime *runtime) {
    if (runtime == NULL || localmotion_current_plan(runtime) != NULL) {
        return;
    }
    const uint64_t scope_id = localmotion_current_task_id(runtime);
    if (scope_id == LOCALMOTION_RUNTIME_NO_ID) {
        return;
    }
    localmotion_finalize_aborted_task_retirements(
        runtime, scope_id
    );
    localmotion_leave_task_scope(runtime);
}
