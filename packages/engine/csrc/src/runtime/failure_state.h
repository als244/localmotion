#ifndef LOCALMOTION_INTERNAL_FAILURE_STATE_H
#define LOCALMOTION_INTERNAL_FAILURE_STATE_H

#include <localmotion/runtime.h>

struct LocalMotionMemoryPool;

/* Thread-safe first-cause publication; callers need not hold another lock. */

/* Latch a failure that can say why. The status is the class a caller acts
 * on; the reason names the condition, so a report can explain itself. */
void localmotion_latch_failure_locked(
    LocalMotionRuntime *runtime,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
);

void localmotion_latch_pool_failure_locked(
    LocalMotionRuntime *runtime,
    struct LocalMotionMemoryPool *pool,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
);

/* Publish a failure whose causal task is carried by asynchronous work. */
void localmotion_latch_task_failure(
    LocalMotionRuntime *runtime,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
);

/* A transfer destination can differ from its task's allocation pool. */
void localmotion_latch_task_pool_failure(
    LocalMotionRuntime *runtime,
    struct LocalMotionMemoryPool *pool,
    LocalMotionStatus status,
    LocalMotionFailureReason reason,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t requested_bytes
);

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
);

typedef struct LocalMotionTaskAllocationMismatch {
    uint64_t operation_index;
    uint64_t expected_ordinal;
    uint64_t actual_ordinal;
    uint64_t expected_requested_bytes;
    uint64_t actual_requested_bytes;
    uint64_t expected_charged_bytes;
    uint64_t actual_charged_bytes;
    uint64_t expected_alignment_bytes;
    uint64_t actual_alignment_bytes;
    uint8_t expected_operation;
    uint8_t actual_operation;
} LocalMotionTaskAllocationMismatch;

void localmotion_latch_task_allocation_contract_failure(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskAllocationMismatch *mismatch
);

LocalMotionStatus localmotion_current_status_locked(
    LocalMotionRuntime *runtime
);

LocalMotionStatus localmotion_failure_status(
    const LocalMotionRuntime *runtime
);

#endif
