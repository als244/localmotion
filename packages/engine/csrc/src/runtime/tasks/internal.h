#ifndef LOCALMOTION_RUNTIME_TASKS_INTERNAL_H
#define LOCALMOTION_RUNTIME_TASKS_INTERNAL_H

/*
 * Task records and the dispatcher-thread task scope.
 *
 * A record is the runtime's copy of one task's plan: its inputs, the objects
 * it publishes, the actions it triggers, and the allocation contract it must
 * honour. The scope is thread-local state naming the task a dispatcher thread
 * is currently inside, which is how an allocation finds its origin.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

#include "../objects/internal.h"

typedef struct LocalMotionTaskUpdate {
    LocalMotionObject *object;
    uint64_t plan_object_id;
    uint64_t version_delta;
} LocalMotionTaskUpdate;

typedef struct LocalMotionTaskPublication {
    LocalMotionObject *object;
    uint64_t plan_object_id;
    uint8_t kind;
} LocalMotionTaskPublication;

typedef struct LocalMotionTaskAction {
    LocalMotionObject *object;
    uint64_t plan_object_id;
    uint8_t kind;
    char *trace_label;
} LocalMotionTaskAction;

typedef struct LocalMotionTaskReleaseBinding {
    LocalMotionObject *object;
    LocalMotionQueuedAction *action;
} LocalMotionTaskReleaseBinding;

struct LocalMotionTaskRecord {
    LocalMotionPlan *plan_owner;
    uint64_t task_id;
    char *trace_label;
    LocalMotionObject **inputs;
    uint64_t *input_plan_object_ids;
    uint8_t *input_consistency;
    uint32_t input_count;
    LocalMotionObject **unique_inputs;
    uint32_t unique_input_count;
    uint32_t *input_unique_indices;
    uint32_t *unique_first_positions;
    LocalMotionObjectBinding *input_bindings;
    LocalMotionTaskUpdate *updates;
    uint32_t update_count;
    LocalMotionTaskPublication *publications;
    uint32_t publication_count;
    LocalMotionTaskAction *actions;
    LocalMotionQueuedAction *queued_actions;
    uint32_t action_count;
    LocalMotionTaskReleaseBinding *release_bindings;
    uint32_t release_binding_count;
    LocalMotionTaskAllocationContractStep *allocation_contract_steps;
    uint8_t *allocation_contract_states;
    uint32_t allocation_contract_step_count;
    uint32_t allocation_contract_allocation_count;
    uint8_t enforce_allocation_contract;
    uint64_t maximum_requested_allocation_bytes;
    uint64_t maximum_charged_allocation_bytes;
    uint64_t live_requested_allocation_limit_bytes;
    uint64_t live_charged_allocation_limit_bytes;
    uint64_t dynamic_scratch_maximum_allocation_bytes;
    uint64_t dynamic_scratch_live_limit_bytes;
    _Atomic uint64_t invocation_count;
    _Atomic uint64_t submission_sequence;
    _Atomic uint64_t submission_invocation;
    _Atomic uint64_t acknowledgement_sequence;
    _Atomic uint8_t invocation_active;
    pthread_mutex_t completion_lock;
    LocalMotionEventLease *completion_event;
    uint64_t completion_invocation;
    uint8_t completion_lock_initialized;
    uint8_t completion_required;
    struct LocalMotionTaskRecord *hash_next;
    struct LocalMotionTaskRecord *ownership_next;
};

typedef struct LocalMotionTaskTable {
    pthread_rwlock_t lock;
    LocalMotionTaskRecord **by_id;
    LocalMotionTaskRecord *owned_head;
    uint64_t bucket_count;
    uint8_t lock_initialized;
} LocalMotionTaskTable;

void localmotion_abort_current_task(LocalMotionRuntime *runtime);

uint64_t localmotion_current_plan_id(LocalMotionRuntime *runtime);

uint64_t localmotion_current_task_id(LocalMotionRuntime *runtime);

uint64_t localmotion_current_task_allocation_ordinal(
    LocalMotionRuntime *runtime
);

uint64_t localmotion_current_task_invariant_allocation_ordinal(
    LocalMotionRuntime *runtime
);

int localmotion_current_task_allocation_is_scratch(
    LocalMotionRuntime *runtime
);

uint64_t localmotion_current_task_invocation(LocalMotionRuntime *runtime);

LocalMotionPlan *localmotion_current_plan(LocalMotionRuntime *runtime);

LocalMotionMemoryPool *localmotion_current_allocation_pool(
    LocalMotionRuntime *runtime
);

int localmotion_track_task_retirement(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *lease
);

LocalMotionMemoryLease *localmotion_current_task_retirements(
    LocalMotionRuntime *runtime
);

int localmotion_enter_allocation_scope(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t plan_id,
    uint64_t task_id
);

int localmotion_claim_task_invocation(
    const LocalMotionTaskRecord *record
);

int localmotion_enter_claimed_task_scope(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record
);

void localmotion_release_task_invocation(
    const LocalMotionTaskRecord *record
);

LocalMotionStatus localmotion_validate_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
);

uint64_t localmotion_commit_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t requested_bytes,
    uint64_t charged_bytes
);

LocalMotionStatus localmotion_release_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t origin_task_id,
    uint64_t origin_task_invocation,
    uint64_t allocation_ordinal,
    int allocation_is_scratch,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
);

LocalMotionStatus localmotion_validate_task_allocation_complete(
    LocalMotionRuntime *runtime
);

void localmotion_leave_task_scope(LocalMotionRuntime *runtime);

int localmotion_task_table_initialize(
    LocalMotionTaskTable *table,
    uint64_t bucket_count
);

void localmotion_task_table_destroy(LocalMotionTaskTable *table);

void localmotion_task_table_clear(LocalMotionTaskTable *table);

LocalMotionTaskRecord *localmotion_task_table_acquire(
    LocalMotionTaskTable *table,
    uint64_t task_id
);

LocalMotionQueuedAction *localmotion_task_release_action(
    const LocalMotionTaskRecord *record,
    const LocalMotionObject *object
);

void localmotion_task_clear_pending_handoffs(
    const LocalMotionTaskRecord *record
);

char *localmotion_copy_action_trace_label(
    const LocalMotionRuntimeAction *action,
    uint64_t task_id,
    uint64_t size_bytes
);

LocalMotionStatus localmotion_after_task_record(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record,
    LocalMotionBackendStream compute_stream
);

/* The task table's own parts; see task_table.c for what each file is. */
uint64_t localmotion_task_bucket(
    const LocalMotionTaskTable *table,
    uint64_t task_id
);

LocalMotionTaskRecord *localmotion_task_find_unlocked(
    const LocalMotionTaskTable *table,
    uint64_t task_id
);

void localmotion_task_destroy_record(LocalMotionTaskRecord *record);

LocalMotionStatus localmotion_task_publish_completion(
    const LocalMotionTaskRecord *record, LocalMotionEventLease *event
);

int localmotion_task_snapshot_completion(
    LocalMotionTaskRecord *record, uint64_t invocation, LocalMotionEventLease **event
);

int localmotion_task_compare_release_bindings(const void *left, const void *right);

int localmotion_task_same_description(
    const LocalMotionTaskRecord *record,
    const LocalMotionTaskDescription *description
);

LocalMotionTaskRecord *localmotion_task_create_record(
    LocalMotionPlan *plan,
    const LocalMotionTaskDescription *description
);

int localmotion_task_valid_allocation_contract(
    const LocalMotionTaskDescription *description
);

#endif
