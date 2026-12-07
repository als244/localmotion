/* One action handled: which stage it is in, and the two queued paths --
 * a release that gives capacity back, or a transfer onto a queue. */
#define _GNU_SOURCE

#include "internal.h"

#include <stdint.h>
#include <stdlib.h>

/*
 * A release gives capacity back: it waits for the task that last read the
 * object, then retires the execution lease. Nothing is copied, so the action
 * finishes here rather than on a transfer queue.
 */
static int handle_release_locked(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionObject *object = action->object;
    if (action->trigger_event == NULL) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_BACKEND_FAILURE,
            LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
            object->object_id,
            object->allocation_id,
            0U
        );
        pthread_mutex_unlock(&object->lock);
        return -1;
    }
    const int complete = localmotion_event_lease_is_complete(
        action->trigger_event
    );
    if (complete) {
        if (!localmotion_memory_pool_try_lock_reclamation(
                action->plan_owner->execution_pool
            )) {
            pthread_mutex_unlock(&object->lock);
            return 0;
        }
        LocalMotionMemoryLease *allocation =
            localmotion_find_lease(
                action->plan_owner->execution_pool,
                object->allocation_id
            );
        if (allocation == NULL) {
            localmotion_memory_pool_unlock_reclamation(
                action->plan_owner->execution_pool
            );
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                object->allocation_id,
                0U
            );
            pthread_mutex_unlock(&object->lock);
            return -1;
        }
        if (action->handoff_lease != NULL) {
            if (allocation != action->handoff_lease ||
                allocation->generation !=
                    action->handoff_generation ||
                allocation->bound_object == NULL ||
                allocation->bound_object == object) {
                localmotion_memory_pool_unlock_reclamation(
                    action->plan_owner->execution_pool
                );
                localmotion_action_latch_failure(
                    runtime,
                    action,
                    LOCALMOTION_STATUS_INVALID_STATE,
                    LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                    object->object_id,
                    allocation->allocation_id,
                    allocation->requested_bytes
                );
                pthread_mutex_unlock(&object->lock);
                return -1;
            }
            object->retired_generation = object->generation;
            object->retired_execution_pointer = allocation->pointer;
            object->allocation_id = LOCALMOTION_RUNTIME_NO_ID;
            LocalMotionObjectLocation *execution =
                localmotion_plan_execution_location(
                    action->plan_owner, object
                );
            const LocalMotionObjectLocation *spill =
                localmotion_plan_spill_location(
                    action->plan_owner, object
                );
            execution->lease = NULL;
            execution->current = 0U;
            object->residency = spill->current
                ? LOCALMOTION_OBJECT_SPILL_ONLY
                : LOCALMOTION_OBJECT_RELEASED;
            localmotion_memory_pool_unlock_reclamation(
                action->plan_owner->execution_pool
            );
            pthread_mutex_unlock(&object->lock);
            localmotion_action_complete(runtime, action);
            return 2;
        }
        if (allocation->bound_object != object) {
            localmotion_memory_pool_unlock_reclamation(
                action->plan_owner->execution_pool
            );
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                allocation->allocation_id,
                allocation->requested_bytes
            );
            pthread_mutex_unlock(&object->lock);
            return -1;
        }
        if (action->retires_when_processed &&
            localmotion_memory_pool_begin_retirement_locked(
                allocation, NULL, 0
            ) != 0) {
            localmotion_memory_pool_unlock_reclamation(
                action->plan_owner->execution_pool
            );
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                allocation->allocation_id,
                allocation->requested_bytes
            );
            pthread_mutex_unlock(&object->lock);
            return -1;
        }
        object->retired_generation = object->generation;
        object->retired_execution_pointer = allocation->pointer;
        allocation->release_task_id = action->task_id;
        localmotion_release_lease_locked(runtime, allocation);
        localmotion_memory_pool_unlock_reclamation(
            action->plan_owner->execution_pool
        );
        object->allocation_id = LOCALMOTION_RUNTIME_NO_ID;
        LocalMotionObjectLocation *execution =
            localmotion_plan_execution_location(
                action->plan_owner, object
            );
        const LocalMotionObjectLocation *spill =
            localmotion_plan_spill_location(
                action->plan_owner, object
            );
        execution->lease = NULL;
        execution->current = 0U;
        object->residency = spill->current
            ? LOCALMOTION_OBJECT_SPILL_ONLY
            : LOCALMOTION_OBJECT_RELEASED;
        pthread_mutex_unlock(&object->lock);
        localmotion_action_complete(runtime, action);
        return 2;
    }
    pthread_mutex_unlock(&object->lock);
    return 0;
}

/*
 * A fetch, an eviction or a write-back: capacity is owned by the time the
 * action is queued, so what remains is waiting for its trigger, proving the
 * destination may be written, claiming the queue, and dispatching the copy.
 */
static int handle_transfer_locked(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionObject *object = action->object;
    if (action->collective_sequence != 0U &&
        action->collective_sequence != atomic_load_explicit(
            &runtime->submitted_collective_sequence, memory_order_relaxed
        ) + 1U) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    LocalMotionObjectLocation *spill =
        localmotion_plan_spill_location(
            action->plan_owner, object
        );
    const int copies_to_spill =
        action->kind == LOCALMOTION_RUNTIME_EVICT ||
        (action->kind == LOCALMOTION_RUNTIME_WRITE_BACK &&
         !action->skips_copy);
    if ((action->kind == LOCALMOTION_RUNTIME_FETCH &&
         action->destination_lease == NULL) ||
        (copies_to_spill && spill->lease == NULL &&
         action->destination_lease == NULL)) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object->object_id,
            object->allocation_id,
            object->size_bytes
        );
        pthread_mutex_unlock(&object->lock);
        return -1;
    }
    if (copies_to_spill &&
        object->residency == LOCALMOTION_OBJECT_FETCHING) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    /* Capacity is owned; transfer dispatch still obeys the task. */
    if (action->trigger_event == NULL) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_BACKEND_FAILURE,
            LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
            object->object_id,
            object->allocation_id,
            0U
        );
        pthread_mutex_unlock(&object->lock);
        return -1;
    }
    const int trigger_complete =
        action->kind == LOCALMOTION_RUNTIME_FETCH ||
        action->collective_sequence != 0U ||
        localmotion_event_lease_is_complete(action->trigger_event);
    if (!trigger_complete) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (action->kind == LOCALMOTION_RUNTIME_WRITE_BACK &&
        action->skips_copy) {
        /* The spill copy already held this version when the
         * action was scheduled: nothing to copy. */
        pthread_mutex_unlock(&object->lock);
        localmotion_action_complete(runtime, action);
        return 2;
    }
    /*
     * A causal destination owns capacity from the trigger, but it
     * cannot enter a transfer queue until its predecessor has
     * published the event that makes address reuse safe.  Leave
     * it queued so it cannot occupy and stall the queue head.
     */
    pthread_mutex_unlock(&object->lock);
    const int dependency_ready =
        localmotion_action_destination_ready(action);
    pthread_mutex_lock(&object->lock);
    if (dependency_ready < 0) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_PLAN_VIOLATION,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object->object_id,
            object->allocation_id,
            object->size_bytes
        );
        pthread_mutex_unlock(&object->lock);
        return -1;
    }
    if (!dependency_ready) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (!localmotion_object_action_is_head_locked(object, action) ||
        action->state != LOCALMOTION_ACTION_QUEUED) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
        LocalMotionObjectLocation *spill =
            localmotion_plan_spill_location(
                action->plan_owner, object
            );
        if (object->residency !=
                LOCALMOTION_OBJECT_SPILL_ONLY ||
            spill->lease == NULL || !spill->current ||
            spill->version != object->authoritative_version) {
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_PLAN_VIOLATION,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                object->allocation_id,
                object->size_bytes
            );
            pthread_mutex_unlock(&object->lock);
            return -1;
        }
    }
    LocalMotionTransferQueue *queue =
        localmotion_transfer_queue_for_action(runtime, action);
    if (!localmotion_transfer_queue_claim(queue, action)) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
        /*
         * Only enqueue reuse waits once this fetch owns its queue turn.
         * A ready fetch behind a blocked head can be polled many times;
         * those polls must neither flood the stream with duplicate waits
         * nor place this fetch's dependencies before earlier transfers.
         * Drop the object lock: a predecessor may evict this same object,
         * and resolving its event takes that lock internally.
         */
        pthread_mutex_unlock(&object->lock);
        const LocalMotionStatus dependency_wait_status =
            localmotion_fixed_layout_insert_dependency_waits(
                action->plan_owner,
                LOCALMOTION_FIXED_ACTION_DESTINATION,
                action->task_id,
                action->action_ordinal,
                action->activation_generation,
                action->route->stream
            );
        pthread_mutex_lock(&object->lock);
        if (dependency_wait_status != LOCALMOTION_STATUS_OK) {
            localmotion_action_latch_failure(
                runtime,
                action,
                dependency_wait_status,
                LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
                object->object_id,
                object->allocation_id,
                object->size_bytes
            );
            pthread_mutex_unlock(&object->lock);
            return -1;
        }
    }
    int dispatched = action->kind == LOCALMOTION_RUNTIME_FETCH
        ? localmotion_action_dispatch_fetch_locked(runtime, action)
        : localmotion_action_dispatch_evict_locked(runtime, action);
    if (dispatched < 0) {
        pthread_mutex_unlock(&object->lock);
        return -1;
    }
    if (dispatched == LOCALMOTION_DISPATCH_RETRY) {
        /* The lane wants the next poll. It was claimed, so it has to go back. */
        localmotion_transfer_queue_return(queue, action);
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (dispatched != 0) {
        if (action->collective_sequence != 0U) {
            atomic_store_explicit(
                &runtime->submitted_collective_sequence,
                action->collective_sequence, memory_order_release
            );
        }
        localmotion_transfer_queue_publish_inflight(queue, action);
    }
    pthread_mutex_unlock(&object->lock);
    return dispatched;
}

int localmotion_action_handle(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionObject *object = action->object;
    if (pthread_mutex_trylock(&object->lock) != 0) {
        return 0;
    }
    if (!localmotion_object_action_is_head_locked(object, action)) {
        pthread_mutex_unlock(&object->lock);
        return 0;
    }
    if (action->state != LOCALMOTION_ACTION_QUEUED) {
        return localmotion_action_finish_locked(runtime, action);
    }
    return action->kind == LOCALMOTION_RUNTIME_RELEASE
        ? handle_release_locked(runtime, action)
        : handle_transfer_locked(runtime, action);
}
