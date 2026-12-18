#ifndef LOCALMOTION_RUNTIME_OBJECTS_INTERNAL_H
#define LOCALMOTION_RUNTIME_OBJECTS_INTERNAL_H

/*
 * Logical objects and the actions queued against them.
 *
 * An object is the unit a plan names. Its bytes may sit in more than one pool
 * at once, so it holds one location per pool and one authoritative version.
 * A queued action is a pending fetch, eviction or release against an object.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

#include "../memory/internal.h"

/* Objects and transfers refer to each other: a queued action names the route
 * that will carry it, and a queue holds the actions waiting on that route. */
typedef struct LocalMotionTaskRecord LocalMotionTaskRecord;

typedef struct LocalMotionTaskRecord LocalMotionTaskRecord;

typedef struct LocalMotionQueuedAction LocalMotionQueuedAction;

typedef struct LocalMotionRouteState LocalMotionRouteState;

struct LocalMotionObject {
    LocalMotionRuntime *runtime;
    uint64_t object_id;
    uint64_t size_bytes;
    uint8_t has_transfer;
    LocalMotionObjectTransfer transfer;
    _Atomic uint32_t references;
    _Atomic uint32_t owners;
    _Atomic uint8_t registration_owned;
    _Atomic uint8_t detached;
    pthread_mutex_t lock;
    LocalMotionObjectLocation *locations;
    uint32_t location_count;
    uint64_t generation;
    uint64_t authoritative_version;
    uint64_t allocation_id;
    uint8_t retain_spill_copy;
    uint8_t residency;
    /*
     * Number of queued fetch generations that have not yet published a
     * readiness event.  This must be a count rather than a Boolean: the
     * dispatcher can enqueue a later release/fetch cycle while an earlier fetch
     * for the same object is still in flight.
     */
    _Atomic uint32_t unpublished_fetch_count;
    LocalMotionEventLease *readiness_event;
    uint8_t has_readiness_event;
    uint64_t retired_generation;
    void *retired_execution_pointer;
    LocalMotionQueuedAction *action_head;
    LocalMotionQueuedAction *action_tail;
    struct LocalMotionObject *ownership_next;
    struct LocalMotionObject **ownership_previous_link;
    struct LocalMotionObject *id_index_next;
};

static inline uint64_t localmotion_object_spill_bytes(const LocalMotionObject *object) {
    return object->has_transfer ? object->transfer.spill_size_bytes : object->size_bytes;
}

static inline uint64_t localmotion_object_pool_bytes(
    const LocalMotionObject *object, const LocalMotionMemoryPool *pool
) {
    return pool->kind == LOCALMOTION_POOL_DEVICE
        ? object->size_bytes : localmotion_object_spill_bytes(object);
}

struct LocalMotionObjectHandle {
    LocalMotionRuntime *runtime;
    LocalMotionObject *object;
};

typedef struct LocalMotionObjectTable {
    pthread_rwlock_t lock;
    uint8_t lock_initialized;
    LocalMotionObject *owned_head;
    LocalMotionObject **by_id;
    uint64_t bucket_count;
} LocalMotionObjectTable;

typedef enum LocalMotionQueuedActionState {
    LOCALMOTION_ACTION_QUEUED = 0,
    LOCALMOTION_ACTION_IN_FLIGHT = 1,
    LOCALMOTION_ACTION_FINISHED = 2,
} LocalMotionQueuedActionState;

struct LocalMotionQueuedAction {
    uint64_t task_id;
    uint64_t plan_object_id;
    uint64_t action_ordinal;
    uint64_t activation_generation;
    uint64_t completed_generation;
    uint64_t collective_sequence;
    uint8_t kind;
    uint8_t state;
    LocalMotionMemoryLease *destination_lease;
    LocalMotionObject *object;
    LocalMotionPlan *plan_owner;
    LocalMotionRouteState *route;
    LocalMotionEventLease *trigger_event;
    LocalMotionEventLease *completion_event;
    LocalMotionEventLease *dependency_event;
    LocalMotionEventLease *copy_event;
    LocalMotionEventLease *previous_fetch;
    /* A compound operation includes conversion/collectives beyond physical I/O.
       Its interval encloses both streams, only while tracing. */
    LocalMotionStreamInterval compound_interval;
    uint64_t compound_issued_ns;
    /*
     * What the lane called this transfer, from `copy`, or 0 when the lane kept
     * nothing about it. Read once at completion, which retires it -- so this
     * is the lane's own physical-I/O measurement, separate from a compound
     * transfer's enclosing interval.
     */
    uint64_t lane_handle;
    const char *trace_label;
    uint8_t owns_trace_label;
    uint8_t has_completion_event;
    uint8_t processing;
    uint8_t admitted;
    uint8_t active;
    uint8_t produces_current_execution;
    uint8_t produces_current_spill;
    /*
     * A zero-copy publication may replace this action's logical source with
     * another object while preserving the same physical lease. Admission
     * resolves the release action directly; publication records the exact
     * lease generation here without building an object-ID handoff chain.
     */
    LocalMotionMemoryLease *handoff_lease;
    uint64_t handoff_generation;
    /*
     * A final fetch may be handed to the caller after its readiness event is
     * published but before the worker observes completion.  The caller owns
     * the execution lease immediately; this retained metadata lets the worker
     * finish source cleanup without keeping the logical object resident.
     */
    LocalMotionMemoryLease *caller_handoff_lease;
    uint64_t caller_handoff_generation;
    uint64_t scheduled_version;
    struct LocalMotionQueuedAction *previous;
    struct LocalMotionQueuedAction *next;
    struct LocalMotionQueuedAction *object_previous;
    struct LocalMotionQueuedAction *object_next;
    struct LocalMotionQueuedAction *queue_previous;
    struct LocalMotionQueuedAction *queue_next;
    uint8_t queue_state;
    /* A write-back scheduled while the spill copy was already current:
       nothing to copy, so it never enters the queue. */
    uint8_t skips_copy;
    /* A release scheduled behind a pending write-back of its object: the
       copy still reads the source, so the worker retires it when it
       reaches the release rather than at the trigger. */
    uint8_t retires_when_processed;
};

typedef struct LocalMotionActionQueue {
    pthread_mutex_t lock;
    LocalMotionQueuedAction *head;
    LocalMotionQueuedAction *tail;
    _Atomic uint64_t count;
    uint8_t lock_initialized;
} LocalMotionActionQueue;

LocalMotionObject *localmotion_find_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id
);

int localmotion_object_table_initialize(
    LocalMotionObjectTable *table,
    uint64_t bucket_count
);

void localmotion_object_table_destroy(LocalMotionObjectTable *table);

LocalMotionObject *localmotion_object_table_find(
    const LocalMotionObjectTable *table,
    uint64_t object_id
);

LocalMotionObject *localmotion_object_table_acquire(
    LocalMotionObjectTable *table,
    uint64_t object_id
);

int localmotion_object_table_insert(
    LocalMotionObjectTable *table,
    LocalMotionObject *object
);

int localmotion_object_table_remove(
    LocalMotionObjectTable *table,
    LocalMotionObject *object
);

int localmotion_object_table_rekey(
    LocalMotionObjectTable *table,
    LocalMotionObject *object,
    uint64_t replacement_object_id
);

void localmotion_object_retain(LocalMotionObject *object);

void localmotion_object_release(LocalMotionObject *object);

LocalMotionStatus localmotion_object_owner_retain(
    LocalMotionObject *object
);

LocalMotionStatus localmotion_object_owner_release(
    LocalMotionObject *object
);

LocalMotionStatus localmotion_object_schedule_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
);

int localmotion_object_action_is_head_locked(
    const LocalMotionObject *object,
    const LocalMotionQueuedAction *action
);

int localmotion_object_reset_admitted_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
);

void localmotion_object_note_fetch_queued_locked(LocalMotionObject *object);

int localmotion_object_note_fetch_published_locked(LocalMotionObject *object);

int localmotion_object_note_fetch_discarded_locked(LocalMotionObject *object);

int localmotion_object_has_unpublished_fetch(
    const LocalMotionObject *object
);

/* Called without the object lock so the worker can publish the fetched lease. */
LocalMotionStatus localmotion_object_wait_for_fetch_submission(
    const LocalMotionObject *object
);

int localmotion_object_remove_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
);

void localmotion_object_acquisitions_clear(LocalMotionPlan *plan);

LocalMotionStatus localmotion_acquire_object_bindings(
    LocalMotionRuntime *runtime,
    const LocalMotionPlan *plan,
    uint64_t trace_task_id,
    LocalMotionObject *const *unique_objects,
    uint32_t unique_object_count,
    const uint32_t *object_unique_indices,
    const uint32_t *unique_first_positions,
    uint32_t object_count,
    LocalMotionBackendStream consumer_stream,
    LocalMotionObjectBinding *bindings,
    uint32_t binding_capacity
);

LocalMotionStatus localmotion_object_transfer_to_caller(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *execution_pool,
    LocalMotionMemoryPool *spill_pool,
    LocalMotionObject *object,
    LocalMotionBackendStream consumer_stream,
    const void *expected_pointer,
    uint64_t expected_generation,
    uint64_t expected_allocation_id,
    uint8_t validate_expected,
    LocalMotionAllocation *allocation
);

LocalMotionStatus localmotion_object_bind_allocation(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionObject *object,
    const void *pointer,
    const LocalMotionTaskRecord *task,
    LocalMotionObjectBinding *binding
);

LocalMotionStatus localmotion_object_replace_allocation(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionObject *object,
    const void *pointer,
    LocalMotionObjectBinding *binding
);

#endif
