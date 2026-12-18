/* A transfer onto its stream: the destination's dependency, the copy, and
 * the events that order both against the compute stream. */
#define _GNU_SOURCE

#include "internal.h"

#include <stdint.h>
#include <stdlib.h>

static int submit_transfer_copy(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action,
    const LocalMotionRouteState *route,
    void *destination,
    const void *source,
    uint64_t bytes
) {
    const char *fallback = action->kind == LOCALMOTION_RUNTIME_FETCH
        ? "localmotion.runtime.transfer.fetch.unlabeled"
        : "localmotion.runtime.transfer.evict.unlabeled";
    const LocalMotionProfilerRange range = localmotion_profiler_range_begin(
        runtime,
        action->trace_label == NULL ? fallback : action->trace_label
    );
    localmotion_trace_action_context(action);
    const int status = action->object->has_transfer
        ? localmotion_compound_transfer(runtime, action, destination, source)
        : route->operations->copy(
            route->lane, destination, source, bytes, &action->lane_handle
        );
    localmotion_trace_action_context(NULL);
    localmotion_profiler_range_end(runtime, range);
    return status;
}

/*
 * A plain transfer is measured by the lane that moves it.
 *
 * `copy` hands back a handle naming the transfer, or 0 when the lane kept
 * nothing -- which is what every lane answers when no trace is running. The
 * handle rides the action to completion, where the one query that reads it
 * also retires it. A compound interval starts on the lane stream and ends
 * on the stream that joins the full conversion, including any collective.
 */

static LocalMotionRouteState *route_for_action(
    const LocalMotionQueuedAction *action
) {
    return action == NULL ? NULL : action->route;
}

int localmotion_action_destination_ready(LocalMotionQueuedAction *action) {
    const int fixed_ready =
        localmotion_fixed_layout_dependencies_published(
            action->plan_owner,
            LOCALMOTION_FIXED_ACTION_DESTINATION,
            action->task_id,
            action->action_ordinal,
            action->activation_generation
        );
    if (fixed_ready <= 0) {
        return fixed_ready;
    }
    LocalMotionMemoryLease *lease = action->destination_lease;
    if (lease == NULL) {
        return 1;
    }
    if (lease->pool == NULL) {
        return 0;
    }
    LocalMotionMemoryPool *pool = lease->pool;
    if (!localmotion_memory_pool_try_lock_reservation(pool)) {
        return 0;
    }
    const int ready = lease->state != LOCALMOTION_LEASE_SUCCESSOR_RESERVED ||
        (lease->causal_predecessor != NULL &&
         lease->causal_predecessor->causal_event != NULL);
    localmotion_memory_pool_unlock_reservation(pool);
    return ready;
}

static int acquire_reserved_destination(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionMemoryLease *lease = action->destination_lease;
    if (lease == NULL || lease->pool == NULL) {
        return -1;
    }
    LocalMotionMemoryPool *pool = lease->pool;
    localmotion_memory_pool_lock_reservation(pool);
    LocalMotionEventLease *dependency_event = NULL;
    const int status = action->kind == LOCALMOTION_RUNTIME_FETCH
        ? localmotion_acquire_reserved_lease_locked(
            runtime, lease, &dependency_event
        )
        : localmotion_memory_pool_acquire_reserved_lease_locked(
            lease, &dependency_event
        );
    localmotion_memory_pool_unlock_reservation(pool);
    localmotion_memory_pool_relinquish_reservation(pool);
    if (status != 0) {
        if (dependency_event != NULL) {
            (void)localmotion_event_lease_release(runtime, dependency_event);
        }
        return status;
    }
    if (dependency_event != NULL) {
        LocalMotionRouteState *route = route_for_action(action);
        /*
         * The destination's dependency, ordered on the lane rather than on a
         * stream. A retry here is treated as a failure on purpose: this runs
         * while the reservation is being taken, before the action is claimed,
         * so there is no claimed action to hand back and no pending head to
         * return it to. A lane that needs retries for its dependency waits
         * would have to move this call to where the trigger wait happens.
         */
        if (route == NULL ||
            route->operations->wait(route->lane, dependency_event->event) != 0) {
            (void)localmotion_event_lease_release(runtime, dependency_event);
            return -1;
        }
        action->dependency_event = dependency_event;
    }
    return status;
}

int localmotion_action_dispatch_evict_locked(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionObject *object = action->object;
    if (object->residency == LOCALMOTION_OBJECT_FETCHING) {
        return 0;
    }
    LocalMotionObjectLocation *execution = localmotion_plan_execution_location(
        action->plan_owner, object
    );
    LocalMotionObjectLocation *spill = localmotion_plan_spill_location(
        action->plan_owner, object
    );
    LocalMotionMemoryLease *allocation = execution->lease;
    if (allocation == NULL || allocation->pointer == NULL ||
        allocation->allocation_id != object->allocation_id ||
        allocation->generation != object->generation) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object->object_id,
            object->allocation_id,
            object->size_bytes
        );
        return -1;
    }
    const uint64_t object_id = object->object_id;
    const uint64_t object_generation = object->generation;
    const uint64_t allocation_id = allocation->allocation_id;
    const uint64_t bytes = localmotion_object_spill_bytes(object);
    void *execution_pointer = allocation->pointer;
    int spill_lease_created = 0;
    if (spill->lease == NULL) {
        if (action->destination_lease == NULL) {
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                object->allocation_id,
                object->size_bytes
            );
            return -1;
        }
        if (acquire_reserved_destination(runtime, action) != 0) {
            localmotion_action_latch_failure(
                runtime,
                action,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object->object_id,
                object->allocation_id,
                object->size_bytes
            );
            return -1;
        }
        spill->lease = action->destination_lease;
        spill->owns_lease = 1U;
        action->destination_lease = NULL;
        spill_lease_created = 1;
    }
    LocalMotionMemoryLease *spill_lease = spill->lease;
    LocalMotionEventLease *trigger_event = action->trigger_event;
    if (trigger_event == NULL) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object_id,
            allocation_id,
            bytes
        );
        return -1;
    }
    localmotion_event_lease_retain(trigger_event);
    pthread_mutex_unlock(&object->lock);

    LocalMotionEventLease *completion_event = NULL;
    LocalMotionRouteState *route = route_for_action(action);
    LocalMotionStatus event_status = localmotion_event_lease_create_locked(
        runtime, &completion_event
    );
    int backend_failed = event_status != LOCALMOTION_STATUS_OK || route == NULL;
    int retry = 0;
    if (!backend_failed) {
        const int waited =
            route->operations->wait(route->lane, trigger_event->event);
        if (waited < 0) {
            backend_failed = 1;
        } else if (waited > 0) {
            /* The lane cannot enqueue this dependency and wants the next poll.
               Undo the events taken for this attempt and let the caller hand
               the action back to its queue. */
            retry = 1;
        }
    }
    if (retry) {
        /*
         * Nothing has been issued, so this attempt simply unwinds: give back
         * both leases and return with the object lock the caller expects held.
         * The action goes back to its queue's head, not its tail, so the order
         * the boundaries triggered survives the retry.
         *
         * No shipped lane returns this -- the host-device, SSD and remote
         * lanes all wait device-side and always enqueue. It is here because
         * the contract lets a lane that cannot enqueue a device dependency ask
         * for it.
         */
        if (completion_event != NULL) {
            (void)localmotion_event_lease_release(runtime, completion_event);
        }
        (void)localmotion_event_lease_release(runtime, trigger_event);
        pthread_mutex_lock(&object->lock);
        return LOCALMOTION_DISPATCH_RETRY;
    }
    if (!backend_failed && (submit_transfer_copy(
            runtime,
            action,
            route,
            spill_lease->pointer,
            execution_pointer,
            bytes
        ) != 0 || route->operations->signal(
                route->lane, action->lane_handle, completion_event->event
            ) != 0 || localmotion_completion_submit(
                runtime,
                route->stream,
                completion_event,
                object_id,
                allocation_id
            ) != LOCALMOTION_STATUS_OK)) {
        backend_failed = 1;
    }
    if (!backend_failed && action->kind == LOCALMOTION_RUNTIME_EVICT) {
        pthread_mutex_lock(&allocation->pool->lock);
        if (localmotion_memory_pool_publish_retirement_dependency_locked(
                allocation, completion_event
            ) != 0) {
            backend_failed = 1;
        }
        pthread_mutex_unlock(&allocation->pool->lock);
    }
    if (localmotion_event_lease_release(runtime, trigger_event) != 0) {
        backend_failed = 1;
    }
    pthread_mutex_lock(&object->lock);
    if (backend_failed || object->generation != object_generation ||
        execution->lease != allocation ||
        object->allocation_id != allocation_id) {
        if (completion_event != NULL) {
            (void)localmotion_event_lease_release(runtime, completion_event);
        }
        /*
         * Once a causal destination has accepted a predecessor dependency,
         * it cannot safely re-enter the free list on submission failure.
         * Failure latches the runtime; close drains the stream and tears down
         * the owning pool without exposing this range to another allocation.
         */
        (void)spill_lease_created;
        localmotion_action_latch_failure(
            runtime,
            action,
            backend_failed ? LOCALMOTION_STATUS_BACKEND_FAILURE
                           : LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
            object_id,
            allocation_id,
            bytes
        );
        return -1;
    }
    action->completion_event = completion_event;
    action->has_completion_event = 1U;
    action->state = LOCALMOTION_ACTION_IN_FLIGHT;
    if (action->kind == LOCALMOTION_RUNTIME_EVICT) {
        /* A write-back leaves the object readable while it copies. */
        object->residency = LOCALMOTION_OBJECT_EVICTING;
    }
    (void)atomic_fetch_add_explicit(
        &runtime->evict_transfers, 1U, memory_order_acq_rel
    );
    (void)atomic_fetch_add_explicit(
        &runtime->bytes_evicted, bytes, memory_order_acq_rel
    );
    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_TRANSFER_DISPATCHED,
        action->task_id,
        object->object_id,
        allocation_id,
        bytes,
        LOCALMOTION_TRANSFER_EVICT,
        atomic_load_explicit(&runtime->actions.count, memory_order_acquire)
    );
    return 1;
}



/* The worker alone appends and retires the in-flight queue. Put the prior
 * gather's wait AFTER this DMA and before the following one. That bounds
 * the lead to one copy and keeps every ready event in FIFO order, including
 * a plain fetch after a gather. The two gathers already share a stream. */
static int signal_fetch(
    LocalMotionRuntime *runtime, LocalMotionQueuedAction *action,
    LocalMotionEventLease *completion, uint64_t allocation_id
) {
    const LocalMotionRouteState *route = action->route;
    const LocalMotionQueuedAction *prior = route->queue.inflight_tail;
    if (prior != NULL && prior->copy_event != NULL) {
        action->previous_fetch = prior->completion_event;
        localmotion_event_lease_retain(action->previous_fetch);
        if (runtime->backend.wait_event(
                runtime->backend.state, route->stream, action->previous_fetch->event
            ) != 0) return -1;
    }
    LocalMotionBackendStream stream = route->stream;
    if (action->copy_event != NULL) {
        stream = runtime->fetch_collective_stream;
        if (runtime->backend.record_event(
                runtime->backend.state, completion->event, stream
            ) != 0) return -1;
    } else if (route->operations->signal(
            route->lane, action->lane_handle, completion->event
        ) != 0) return -1;
    return localmotion_completion_submit(
        runtime, stream, completion, action->object->object_id, allocation_id
    ) == LOCALMOTION_STATUS_OK ? 0 : -1;
}

int localmotion_action_dispatch_fetch_locked(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    if (action->destination_lease == NULL ||
        localmotion_plan_spill_location(
            action->plan_owner, action->object
        )->lease == NULL) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            action->object->object_id,
            LOCALMOTION_RUNTIME_NO_ID,
            action->object->size_bytes
        );
        return -1;
    }
    LocalMotionObject *object = action->object;
    LocalMotionObjectLocation *execution = localmotion_plan_execution_location(
        action->plan_owner, object
    );
    LocalMotionObjectLocation *spill = localmotion_plan_spill_location(
        action->plan_owner, object
    );
    const uint64_t object_id = object->object_id;
    const uint64_t previous_generation = object->generation;
    const uint64_t authoritative_version = object->authoritative_version;
    const uint64_t spill_version = spill->version;
    const uint64_t bytes = localmotion_object_spill_bytes(object);
    LocalMotionMemoryLease *allocation = action->destination_lease;
    if (acquire_reserved_destination(runtime, action) != 0) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object_id,
            allocation->allocation_id,
            bytes
        );
        return -1;
    }
    action->destination_lease = NULL;
    LocalMotionEventLease *trigger_event = action->trigger_event;
    if (trigger_event == NULL) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object_id,
            allocation->allocation_id,
            bytes
        );
        return -1;
    }
    localmotion_event_lease_retain(trigger_event);
    pthread_mutex_unlock(&object->lock);
    LocalMotionEventLease *completion_event = NULL;
    LocalMotionRouteState *route = route_for_action(action);
    LocalMotionStatus event_status = localmotion_event_lease_create_locked(
        runtime, &completion_event
    );
    int backend_failed = event_status != LOCALMOTION_STATUS_OK || route == NULL;
    int retry = 0;
    if (!backend_failed) {
        const int waited =
            route->operations->wait(route->lane, trigger_event->event);
        if (waited < 0) {
            backend_failed = 1;
        } else if (waited > 0) {
            /* The lane cannot enqueue this dependency and wants the next poll.
               Undo the events taken for this attempt and let the caller hand
               the action back to its queue. */
            retry = 1;
        }
    }
    if (retry) {
        /*
         * Nothing has been issued, so this attempt simply unwinds: give back
         * both leases and return with the object lock the caller expects held.
         * The action goes back to its queue's head, not its tail, so the order
         * the boundaries triggered survives the retry.
         *
         * No shipped lane returns this -- the host-device, SSD and remote
         * lanes all wait device-side and always enqueue. It is here because
         * the contract lets a lane that cannot enqueue a device dependency ask
         * for it.
         */
        if (completion_event != NULL) {
            (void)localmotion_event_lease_release(runtime, completion_event);
        }
        (void)localmotion_event_lease_release(runtime, trigger_event);
        pthread_mutex_lock(&object->lock);
        return LOCALMOTION_DISPATCH_RETRY;
    }
    if (!backend_failed && (submit_transfer_copy(
            runtime,
            action,
            route,
            allocation->pointer,
            spill->lease->pointer,
            bytes
        ) != 0 || signal_fetch(
            runtime, action, completion_event, allocation->allocation_id
        ) != 0)) {
        backend_failed = 1;
    }
    if (!backend_failed && !object->retain_spill_copy) {
        pthread_mutex_lock(&spill->lease->pool->lock);
        if (localmotion_memory_pool_begin_retirement_locked(
                spill->lease, completion_event, 0
            ) != 0) {
            backend_failed = 1;
        }
        pthread_mutex_unlock(&spill->lease->pool->lock);
    }
    if (localmotion_event_lease_release(runtime, trigger_event) != 0) {
        backend_failed = 1;
    }
    pthread_mutex_lock(&object->lock);
    if (backend_failed || object->residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
        object->generation != previous_generation ||
        object->authoritative_version != authoritative_version ||
        spill->version != spill_version || !spill->current) {
        if (completion_event != NULL) {
            (void)localmotion_event_lease_release(runtime, completion_event);
        }
        /* Retain the activated range until failure teardown; see evict. */
        localmotion_action_latch_failure(
            runtime,
            action,
            backend_failed ? LOCALMOTION_STATUS_BACKEND_FAILURE
                           : LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
            object_id,
            allocation->allocation_id,
            bytes
        );
        return -1;
    }
    action->completion_event = completion_event;
    action->has_completion_event = 1U;
    action->state = LOCALMOTION_ACTION_IN_FLIGHT;
    object->allocation_id = allocation->allocation_id;
    execution->lease = allocation;
    object->generation = allocation->generation;
    execution->version = spill->version;
    execution->current = 0U;
    object->readiness_event = completion_event;
    localmotion_event_lease_retain(object->readiness_event);
    object->has_readiness_event = 1U;
    object->residency = LOCALMOTION_OBJECT_FETCHING;
    if (localmotion_object_note_fetch_published_locked(object) != 0) {
        localmotion_action_latch_failure(
            runtime,
            action,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object_id,
            allocation->allocation_id,
            bytes
        );
        return -1;
    }
    (void)atomic_fetch_add_explicit(
        &runtime->fetch_transfers, 1U, memory_order_acq_rel
    );
    (void)atomic_fetch_add_explicit(
        &runtime->bytes_fetched, bytes, memory_order_acq_rel
    );
    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_TRANSFER_DISPATCHED,
        action->task_id,
        object_id,
        allocation->allocation_id,
        bytes,
        LOCALMOTION_TRANSFER_FETCH,
        atomic_load_explicit(&runtime->actions.count, memory_order_acquire)
    );
    return 1;
}
