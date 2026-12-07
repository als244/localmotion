/* Task boundaries, and the allocation scopes outside them. */

#ifndef LOCALMOTION_RUNTIME_TASKS_H
#define LOCALMOTION_RUNTIME_TASKS_H

#include <stdint.h>

#include <localmotion/localmotion.h>
#include <localmotion/backend.h>
#include <localmotion/runtime/vocabulary.h>
#include <localmotion/runtime/descriptions.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------
 * Task boundaries
 *
 * The two calls every planned task runs between, plus the abort that
 * closes a scope the caller cannot close normally. See
 * docs/architecture/task-boundaries.md.
 */

/*
 * Acquire each object's latest binding, waiting for a queued fetch to publish
 * it if needed. Insert readiness waits on consumer_stream.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_acquire_objects_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectAcquisitionHandle *handle,
    uint64_t consumer_stream_handle,
    LocalMotionObjectBinding *bindings,
    uint32_t binding_capacity
);

/* Repeated hot path over the task handle returned by plan admission. */
LOCALMOTION_API LocalMotionStatus
localmotion_before_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream,
    const LocalMotionObjectBinding **bindings,
    uint32_t *binding_count
);

/*
 * Resolves every planned allocation's range-reuse dependency for one task,
 * so the wait belongs to the task boundary rather than to the allocation
 * inside the task that first needs the range.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_wait_task_allocations_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream
);

/* Publish the task's actions. Collective transfers are submitted in order.
 * Ordinary copies may still be queued when this call returns. */
LOCALMOTION_API LocalMotionStatus
localmotion_after_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream compute_stream
);

/*
 * Clears the calling thread's active task scope after frontend execution
 * aborts before after_task. This does not cancel already submitted device work.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_abort_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle
);

/* ------------------------------------------------------------------------
 * Allocation scopes
 *
 * Attributing allocations made outside any task -- isolated allocator
 * measurements -- to a scope that can be closed and audited.
 */

/*
 * Attribute allocator activity to one non-execution scope, for isolated
 * allocator measurements that need causal retirement fences without
 * pretending to execute an admitted task. The end call records completion
 * when the scope retired allocations or another task or allocation depends on
 * this task's completion.
 *
 * `plan_id` names the plan the measurement is for: an id the runtime issued,
 * whose plan need not exist, since a standalone measurement creates none. A
 * scope runs outside any task, so there is no task for the runtime to read a
 * plan from, and the caller names it instead. Without it an allocation that
 * outlives the scope would be attributable to nothing.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_allocation_scope_begin(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t plan_id,
    uint64_t scope_id
);

LOCALMOTION_API LocalMotionStatus
localmotion_allocation_scope_end(
    LocalMotionRuntime *runtime,
    uint64_t scope_id,
    LocalMotionBackendStream stream
);

LOCALMOTION_API void localmotion_allocation_scope_abort(
    LocalMotionRuntime *runtime
);

#ifdef __cplusplus
}
#endif

#endif
