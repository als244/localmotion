#include "../internal.h"

#include <stdlib.h>

typedef struct LocalMotionActionBatch {
    LocalMotionQueuedAction *head;
    LocalMotionQueuedAction *tail;
} LocalMotionActionBatch;

/* Object lock held. Predict storage presence after the preceding actions,
 * independently of whether its bytes still hold the authoritative version.
 * A fresh publication may overwrite a spill value without fetching it first;
 * that existing range remains reusable even when retain_spill_copy is false. */
static int spill_destination_available(
    const LocalMotionPlan *plan,
    LocalMotionObject *object,
    const LocalMotionQueuedAction *before
) {
    int available = localmotion_plan_spill_location(plan, object)->lease != NULL;
    for (const LocalMotionQueuedAction *queued = object->action_head;
         queued != NULL && queued != before;
         queued = queued->object_next) {
        if (queued->kind == LOCALMOTION_RUNTIME_FETCH &&
            !object->retain_spill_copy) {
            available = 0;
        } else if (queued->kind == LOCALMOTION_RUNTIME_EVICT ||
                   queued->kind == LOCALMOTION_RUNTIME_WRITE_BACK) {
            available = 1;
        }
    }
    return available;
}

static void release_reserved_destination(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    LocalMotionMemoryLease *lease = action->destination_lease;
    if (lease == NULL) {
        return;
    }
    action->destination_lease = NULL;
    LocalMotionPlan *plan = action->plan_owner;
    if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
        localmotion_memory_pool_lock_reservation(
            plan->execution_pool
        );
        localmotion_cancel_reservation_locked(runtime, lease);
        localmotion_memory_pool_unlock_reservation(
            plan->execution_pool
        );
        localmotion_memory_pool_relinquish_reservation(
            plan->execution_pool
        );
        return;
    }
    localmotion_memory_pool_lock_reservation(plan->spill_pool);
    (void)localmotion_memory_pool_cancel_reservation_locked(lease);
    localmotion_memory_pool_try_recycle_lease_record_locked(lease);
    localmotion_memory_pool_unlock_reservation(plan->spill_pool);
    localmotion_memory_pool_relinquish_reservation(plan->spill_pool);
}

static LocalMotionStatus try_reserve_action_destination_locked(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action,
    LocalMotionMemoryPool *pool
) {
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    /* The action's own task, not the thread's: a pre-task batch moves memory for
     * a task it does not run. An unadmitted action has no plan to name. */
    const LocalMotionAllocationOrigin origin = {
        .plan_id =
            action->plan_owner != NULL ? action->plan_owner->plan_id : 0U,
        .task_id = action->task_id,
    };
    if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
        const LocalMotionFixedPlacementDescription *fixed =
            action->admitted
            ? localmotion_fixed_layout_find_placement(
                  action->plan_owner,
                  LOCALMOTION_FIXED_ACTION_DESTINATION,
                  action->task_id,
                  action->action_ordinal,
                  action->plan_object_id
              )
            : NULL;
        const LocalMotionFixedPlacementDescription *dynamic =
            action->admitted && fixed == NULL
            ? localmotion_fixed_layout_find_placement(
                  action->plan_owner,
                  LOCALMOTION_DYNAMIC_ACTION_DESTINATION,
                  action->task_id,
                  action->action_ordinal,
                  action->plan_object_id
              )
            : NULL;
        if (action->admitted && action->plan_owner->fixed_layout.sealed &&
            fixed == NULL && dynamic == NULL) {
            return LOCALMOTION_STATUS_PLAN_VIOLATION;
        }
        status = fixed == NULL
            ? localmotion_create_lease_locked(
                  runtime,
                  pool,
                  action->object->size_bytes,
                  pool->minimum_alignment,
                  1,
                  LOCALMOTION_MEMORY_BEST_FIT_LOW,
                  origin,
                  &action->destination_lease
              )
            : localmotion_create_fixed_execution_lease_locked(
                  action->plan_owner,
                  fixed,
                  1,
                  origin,
                  &action->destination_lease
              );
        if (fixed == NULL && status == LOCALMOTION_STATUS_OUT_OF_MEMORY) {
            status = localmotion_create_successor_lease_locked(
                runtime,
                pool,
                action->object->size_bytes,
                pool->minimum_alignment,
                origin,
                &action->destination_lease
            );
        }
    } else {
        action->destination_lease =
            localmotion_memory_pool_acquire_lease_record_locked(
                runtime, pool, origin
            );
        const int reserve_status = action->destination_lease == NULL
            ? -1
            : localmotion_memory_pool_reserve_lease_locked(
                pool,
                action->destination_lease,
                localmotion_object_spill_bytes(action->object),
                pool->minimum_alignment,
                LOCALMOTION_MEMORY_BEST_FIT_LOW
            );
        if (reserve_status != 0) {
            const int successor_status = action->destination_lease == NULL
                ? -1
                : localmotion_memory_pool_reserve_causal_successor_locked(
                    pool,
                    action->destination_lease,
                    localmotion_object_spill_bytes(action->object),
                    pool->minimum_alignment
                );
            if (successor_status != 0) {
                localmotion_memory_pool_try_recycle_lease_record_locked(
                    action->destination_lease
                );
                action->destination_lease = NULL;
                status = successor_status > 0
                    ? LOCALMOTION_STATUS_OUT_OF_MEMORY
                    : LOCALMOTION_STATUS_INTERNAL_FAILURE;
            }
        }
    }
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    if (action->destination_lease->state !=
            LOCALMOTION_LEASE_SUCCESSOR_RESERVED &&
        localmotion_memory_pool_mark_reserved_locked(
            action->destination_lease
        ) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status == LOCALMOTION_STATUS_OK &&
        action->kind == LOCALMOTION_RUNTIME_FETCH) {
        action->destination_lease->bound_object = action->object;
    }
    return status;
}

static LocalMotionStatus reserve_action_destination(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action,
    int destination_required
) {
    if (!destination_required) {
        return LOCALMOTION_STATUS_OK;
    }
    LocalMotionMemoryPool *pool = action->kind == LOCALMOTION_RUNTIME_FETCH
        ? action->plan_owner->execution_pool
        : action->plan_owner->spill_pool;
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    localmotion_memory_pool_lock_reservation(pool);
    for (;;) {
        status = try_reserve_action_destination_locked(runtime, action, pool);
        if (status != LOCALMOTION_STATUS_OUT_OF_MEMORY) {
            break;
        }
        const int eventually_fits =
            localmotion_memory_pool_can_reserve_after_releases_locked(
                pool,
                action->object->size_bytes,
                pool->minimum_alignment
            );
        if (eventually_fits <= 0) {
            status = eventually_fits == 0
                ? LOCALMOTION_STATUS_OUT_OF_MEMORY
                : LOCALMOTION_STATUS_INTERNAL_FAILURE;
            break;
        }
        /*
         * Several completed predecessors may need to coalesce before this
         * destination has one compatible range. Keep reservation priority,
         * release the pool lock so the worker can reclaim those ranges, and
         * actively poll the monotonic capacity epoch. Neither thread sleeps.
         *
         * The release source is polled beside the epoch, because the two
         * answer different questions: the epoch says capacity moved, and the
         * release source says more is still coming. Work can drain without
         * freeing a range, and a wait on the epoch alone would then never
         * end. Giving up returns to the reservation attempt above, which
         * re-reads whether this can ever fit and answers out-of-memory.
         */
        const uint64_t capacity_epoch = atomic_load_explicit(
            &pool->capacity_epoch, memory_order_acquire
        );
        localmotion_memory_pool_unlock_reservation(pool);
        status = LOCALMOTION_STATUS_OK;
        while (atomic_load_explicit(
                   &pool->capacity_epoch, memory_order_acquire
               ) == capacity_epoch &&
               localmotion_memory_pool_has_release_source(pool)) {
            status = localmotion_failure_status(runtime);
            if (status != LOCALMOTION_STATUS_OK ||
                atomic_load_explicit(
                    &runtime->worker_stop, memory_order_acquire
                ) != 0U) {
                break;
            }
            localmotion_cpu_relax();
        }
        while (!localmotion_memory_pool_try_lock_reservation(pool)) {
            localmotion_cpu_relax();
        }
        if (status == LOCALMOTION_STATUS_OK && atomic_load_explicit(
                &runtime->worker_stop, memory_order_acquire
            ) != 0U) {
            status = LOCALMOTION_STATUS_CLOSED;
        }
        if (status != LOCALMOTION_STATUS_OK) {
            break;
        }
    }
    localmotion_memory_pool_unlock_reservation(pool);
    localmotion_memory_pool_relinquish_reservation(pool);

    if (status != LOCALMOTION_STATUS_OK) {
        release_reserved_destination(runtime, action);
        if (status == LOCALMOTION_STATUS_OUT_OF_MEMORY) {
            localmotion_latch_task_pool_failure(
                runtime,
                pool,
                LOCALMOTION_STATUS_NO_PROGRESS,
                LOCALMOTION_FAILURE_REASON_POOL_EXHAUSTED,
                action->task_id,
                action->object->object_id,
                LOCALMOTION_RUNTIME_NO_ID,
                localmotion_object_pool_bytes(action->object, pool)
            );
            return LOCALMOTION_STATUS_NO_PROGRESS;
        }
        localmotion_latch_task_pool_failure(
            runtime,
            pool,
            status,
            LOCALMOTION_FAILURE_REASON_TASK_BOUNDARY_REJECTED,
            action->task_id,
            action->object->object_id,
            LOCALMOTION_RUNTIME_NO_ID,
            localmotion_object_pool_bytes(action->object, pool)
        );
        return status;
    }
    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_DESTINATION_RESERVED,
        action->task_id,
        action->object->object_id,
        action->object->allocation_id,
        localmotion_object_pool_bytes(action->object, pool),
        action->kind,
        action->destination_lease->offset
    );
    return LOCALMOTION_STATUS_OK;
}

static LocalMotionStatus publish_mutations_locked(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record,
    uint64_t *failure_object_id,
    uint64_t *failure_allocation_id
) {
    for (uint32_t index = 0U; index < record->update_count; ++index) {
        const LocalMotionTaskUpdate *update = &record->updates[index];
        LocalMotionObject *object = update->object;
        pthread_mutex_lock(&object->lock);
        if (update->version_delta == 0U ||
            (object->residency != LOCALMOTION_OBJECT_EXECUTION_READY &&
             object->residency != LOCALMOTION_OBJECT_FETCHING) ||
            update->version_delta >
                UINT64_MAX - object->authoritative_version) {
            *failure_object_id = object->object_id;
            *failure_allocation_id = object->allocation_id;
            pthread_mutex_unlock(&object->lock);
            localmotion_latch_failure_locked(
                runtime,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                *failure_object_id,
                *failure_allocation_id,
                0U
            );
            return LOCALMOTION_STATUS_INVALID_STATE;
        }
        object->authoritative_version += update->version_delta;
        localmotion_plan_execution_location(
            record->plan_owner, object
        )->version = object->authoritative_version;
        localmotion_plan_spill_location(
            record->plan_owner, object
        )->current = 0U;
        pthread_mutex_unlock(&object->lock);
    }
    return LOCALMOTION_STATUS_OK;
}

static uint64_t count_task_retirements_locked(
    LocalMotionRuntime *runtime,
    uint64_t task_id
) {
    uint64_t count = 0U;
    LocalMotionMemoryPool *pool = localmotion_current_allocation_pool(runtime);
    if (pool == NULL) {
        return 0U;
    }
    pthread_mutex_lock(&pool->lock);
    for (LocalMotionMemoryLease *allocation =
             localmotion_current_task_retirements(runtime);
         allocation != NULL;
         allocation = allocation->task_retirement_next) {
        if (allocation->logical_freed && allocation->pointer != NULL &&
            allocation->release_task_id == task_id &&
            allocation->retirement_requirements == NULL &&
            allocation->retirement_event == NULL) {
            ++count;
        }
    }
    pthread_mutex_unlock(&pool->lock);
    return count;
}

static LocalMotionStatus record_task_completion_event(
    LocalMotionRuntime *runtime,
    LocalMotionBackendStream compute_stream,
    LocalMotionEventLease **result
) {
    *result = NULL;
    LocalMotionEventLease *event = NULL;
    LocalMotionStatus status = localmotion_event_lease_create_locked(
        runtime, &event
    );
    if (status != LOCALMOTION_STATUS_OK ||
        runtime->backend.record_event(
            runtime->backend.state, event->event, compute_stream
        ) != 0 || localmotion_completion_submit(
            runtime,
            compute_stream,
            event,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID
        ) != LOCALMOTION_STATUS_OK) {
        if (event != NULL) {
            (void)localmotion_event_lease_release(runtime, event);
        }
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    *result = event;
    return LOCALMOTION_STATUS_OK;
}

static void discard_action_batch_locked(
    LocalMotionRuntime *runtime,
    LocalMotionActionBatch *batch
) {
    LocalMotionQueuedAction *action = batch->head;
    while (action != NULL) {
        LocalMotionQueuedAction *next = action->next;
        release_reserved_destination(runtime, action);
        pthread_mutex_lock(&action->object->lock);
        (void)localmotion_object_remove_action_locked(
            action->object, action
        );
        if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
            (void)localmotion_object_note_fetch_discarded_locked(
                action->object
            );
        } else {
            LocalMotionMemoryLease *source =
                localmotion_plan_execution_location(
                    action->plan_owner, action->object
                )->lease;
            if (source != NULL &&
                source->state == LOCALMOTION_LEASE_RETIRE_PENDING) {
                (void)localmotion_memory_pool_cancel_retirement_locked(source);
            }
        }
        LocalMotionEventLease *trigger_event = action->trigger_event;
        action->trigger_event = NULL;
        LocalMotionObject *object = action->object;
        const uint64_t task_id = action->task_id;
        const uint64_t object_id = object->object_id;
        const uint64_t allocation_id = object->allocation_id;
        if (action->admitted) {
            if (localmotion_object_reset_admitted_action_locked(
                    object, action
                ) != 0) {
                localmotion_latch_task_failure(
                    runtime,
                    LOCALMOTION_STATUS_INVALID_STATE,
                    LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                    action->task_id,
                    object->object_id,
                    object->allocation_id,
                    0U
                );
            }
            pthread_mutex_unlock(&object->lock);
        } else {
            pthread_mutex_unlock(&object->lock);
        }
        if (localmotion_event_lease_release(runtime, trigger_event) != 0) {
            localmotion_latch_task_failure(
                runtime,
                LOCALMOTION_STATUS_BACKEND_FAILURE,
                LOCALMOTION_FAILURE_REASON_EVENT_RELEASE_REJECTED,
                task_id,
                object_id,
                allocation_id,
                0U
            );
        }
        if (!action->admitted) {
            localmotion_object_release(object);
            if (action->owns_trace_label) {
                free((void *)action->trace_label);
            }
            free(action);
        }
        action = next;
    }
    *batch = (LocalMotionActionBatch){0};
}

static LocalMotionStatus instantiate_actions_locked(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record,
    LocalMotionEventLease *task_completion_event,
    LocalMotionActionBatch *batch,
    uint64_t *failure_object_id,
    uint64_t *failure_allocation_id,
    LocalMotionFailureReason *failure_reason
) {
    for (uint32_t index = 0U; index < record->action_count; ++index) {
        const LocalMotionTaskAction *action = &record->actions[index];
        LocalMotionObject *object = action->object;
        pthread_mutex_lock(&object->lock);
        *failure_object_id = object->object_id;
        *failure_allocation_id = object->allocation_id;
        LocalMotionQueuedAction *queued = &record->queued_actions[index];
        if (queued->active) {
            pthread_mutex_unlock(&object->lock);
            return LOCALMOTION_STATUS_INVALID_STATE;
        }
        LocalMotionStatus status =
            localmotion_object_schedule_action_locked(
                object, queued
            );
        if (status != LOCALMOTION_STATUS_OK) {
            /* The action was refused by what the object's state allows, not by
             * anything about the boundary, and a report saying only "boundary
             * rejected" sends the reader to the wrong question. */
            *failure_reason = LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED;
            pthread_mutex_unlock(&object->lock);
            return status;
        }
        const uint64_t expected_generation = object->generation;
        const uint64_t expected_version = object->authoritative_version;
        /*
         * A preceding non-retained fetch retires its spill lease. A preceding
         * copy recreates one; a publication without a fetch keeps its old
         * range. Reserve only when this action will actually need a new one.
         */
        const int copies_to_spill =
            action->kind == LOCALMOTION_RUNTIME_EVICT ||
            action->kind == LOCALMOTION_RUNTIME_WRITE_BACK;
        const int destination_required =
            action->kind == LOCALMOTION_RUNTIME_FETCH ||
            (copies_to_spill &&
             !spill_destination_available(record->plan_owner, object, queued));
        queued->active = 1U;
        queued->activation_generation =
            localmotion_current_task_invocation(runtime);
        queued->state = LOCALMOTION_ACTION_QUEUED;
        queued->trigger_event = task_completion_event;
        localmotion_event_lease_retain(task_completion_event);
        if (batch->tail == NULL) {
            batch->head = queued;
        } else {
            queued->previous = batch->tail;
            batch->tail->next = queued;
        }
        batch->tail = queued;
        if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
            localmotion_object_note_fetch_queued_locked(object);
        } else {
            LocalMotionMemoryLease *source =
                localmotion_plan_execution_location(
                    record->plan_owner, object
                )->lease;
            if (source == NULL) {
                pthread_mutex_unlock(&object->lock);
                return LOCALMOTION_STATUS_INVALID_STATE;
            }
            const int keeps_lease_for_handoff =
                action->kind == LOCALMOTION_RUNTIME_RELEASE &&
                queued->handoff_lease == source &&
                queued->handoff_generation == source->generation;
            /*
             * A write-back reads the source and keeps it. A release behind
             * a pending write-back leaves the source in use too: the copy
             * is still reading it, so the worker retires it when it reaches
             * the release, after the copy has landed.
             */
            const int retires_here =
                action->kind != LOCALMOTION_RUNTIME_WRITE_BACK &&
                !queued->retires_when_processed && !keeps_lease_for_handoff;
            if (retires_here) {
                pthread_mutex_lock(
                    &record->plan_owner->execution_pool->lock
                );
                const int retirement_status =
                    localmotion_memory_pool_begin_retirement_locked(
                        source,
                        action->kind == LOCALMOTION_RUNTIME_RELEASE
                            ? task_completion_event
                            : NULL,
                        action->kind == LOCALMOTION_RUNTIME_EVICT
                    );
                pthread_mutex_unlock(
                    &record->plan_owner->execution_pool->lock
                );
                if (retirement_status != 0) {
                    pthread_mutex_unlock(&object->lock);
                    return LOCALMOTION_STATUS_INVALID_STATE;
                }
            }
        }
        pthread_mutex_unlock(&object->lock);
        status = reserve_action_destination(
            runtime, queued, destination_required
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
        pthread_mutex_lock(&object->lock);
        const int unchanged = object->generation == expected_generation &&
            object->authoritative_version == expected_version;
        pthread_mutex_unlock(&object->lock);
        if (!unchanged) {
            return LOCALMOTION_STATUS_INVALID_STATE;
        }
    }
    return LOCALMOTION_STATUS_OK;
}

static LocalMotionStatus attach_task_retirements_locked(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionEventLease *task_completion_event
) {
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    LocalMotionMemoryPool *pool = localmotion_current_allocation_pool(runtime);
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    pthread_mutex_lock(&pool->lock);
    for (LocalMotionMemoryLease *allocation =
             localmotion_current_task_retirements(runtime);
         allocation != NULL;
         allocation = allocation->task_retirement_next) {
        if (!allocation->logical_freed || allocation->pointer == NULL ||
            allocation->release_task_id != task_id ||
            allocation->retirement_requirements != NULL ||
            allocation->retirement_event != NULL) {
            continue;
        }
        if (localmotion_memory_pool_publish_retirement_dependency_locked(
                allocation, task_completion_event
            ) != 0) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            break;
        }
        allocation->retirement_event = task_completion_event;
        localmotion_event_lease_retain(task_completion_event);
        status = localmotion_retirement_enqueue_locked(runtime, allocation);
        if (status != LOCALMOTION_STATUS_OK) {
            break;
        }
    }
    pthread_mutex_unlock(&pool->lock);
    return status;
}

static void publish_action_batch_locked(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record,
    LocalMotionActionBatch *batch
) {
    if (batch->head == NULL) {
        return;
    }
    /* A destination may reuse bytes released by this batch. Submit the
       collective write-backs first, then the collective fetches, preserving
       each directional FIFO. This order is independent of event poll timing. */
    for (uint8_t direction = 2U; direction > 0U; --direction) {
        for (LocalMotionQueuedAction *item = batch->head; item != NULL;
             item = item->next) {
            if (direction == 2U) {
                item->collective_sequence = 0U;
            }
            const uint8_t bit = item->kind == LOCALMOTION_RUNTIME_FETCH ? 1U
                : item->kind == LOCALMOTION_RUNTIME_EVICT ||
                  (item->kind == LOCALMOTION_RUNTIME_WRITE_BACK && !item->skips_copy)
                    ? 2U : 0U;
            if (bit == direction && item->object->has_transfer &&
                (item->object->transfer.collective_directions & bit) != 0U) {
                item->collective_sequence = ++runtime->next_collective_sequence;
            }
            if (item == batch->tail) {
                break;
            }
        }
    }
    (void)atomic_fetch_add_explicit(
        &record->plan_owner->pending_actions,
        record->action_count,
        memory_order_release
    );
    const uint64_t published_count = atomic_load_explicit(
        &runtime->actions.count, memory_order_acquire
    ) + record->action_count;
    for (LocalMotionQueuedAction *queued = batch->head; queued != NULL;
         queued = queued->next) {
        /* Complete dispatcher bookkeeping before the worker can see it. */
        if (queued->kind == LOCALMOTION_RUNTIME_RELEASE ||
            queued->kind == LOCALMOTION_RUNTIME_EVICT) {
            (void)atomic_fetch_add_explicit(
                &runtime->pending_capacity_actions, 1U, memory_order_release
            );
            (void)atomic_fetch_add_explicit(
                &record->plan_owner->execution_pool->pending_capacity_actions,
                1U,
                memory_order_release
            );
        }
        pthread_mutex_lock(&queued->object->lock);
        const uint64_t object_id = queued->object->object_id;
        const uint64_t allocation_id = queued->object->allocation_id;
        const uint64_t size_bytes = queued->object->size_bytes;
        pthread_mutex_unlock(&queued->object->lock);
        localmotion_append_trace_event_locked(
            runtime,
            LOCALMOTION_TRACE_ACTION_QUEUED,
            record->task_id,
            object_id,
            allocation_id,
            size_bytes,
            queued->kind,
            published_count
        );
        LocalMotionTransferQueue *queue = localmotion_transfer_queue_for_action(
            runtime, queued
        );
        if (queue != NULL) {
            localmotion_transfer_queue_enqueue(queue, queued);
        }
        if (queued == batch->tail) {
            break;
        }
    }
    pthread_mutex_lock(&runtime->actions.lock);
    if (runtime->actions.tail == NULL) {
        runtime->actions.head = batch->head;
    } else {
        batch->head->previous = runtime->actions.tail;
        runtime->actions.tail->next = batch->head;
    }
    runtime->actions.tail = batch->tail;
    (void)atomic_fetch_add_explicit(
        &runtime->actions.count, record->action_count, memory_order_release
    );
    pthread_mutex_unlock(&runtime->actions.lock);
    /* Publishing the action count is the final mutable batch operation. */
    *batch = (LocalMotionActionBatch){0};
}

static LocalMotionStatus await_worker_submission(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record
) {
    if (record->action_count == 0U) {
        return LOCALMOTION_STATUS_OK;
    }
    LocalMotionTaskRecord *mutable_record =
        (LocalMotionTaskRecord *)record;
    const uint64_t sequence = atomic_fetch_add_explicit(
        &runtime->next_worker_submission_sequence, 1U, memory_order_acq_rel
    ) + 1U;
    atomic_store_explicit(
        &mutable_record->submission_invocation,
        localmotion_current_task_invocation(runtime),
        memory_order_relaxed
    );
    atomic_store_explicit(
        &mutable_record->submission_sequence, sequence, memory_order_release
    );

    LocalMotionTaskRecord *expected = NULL;
    while (!atomic_compare_exchange_weak_explicit(
        &runtime->worker_submission,
        &expected,
        mutable_record,
        memory_order_release,
        memory_order_acquire
    )) {
        expected = NULL;
        const LocalMotionStatus status =
            localmotion_failure_status(runtime);
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
        if (atomic_load_explicit(
                &runtime->worker_stop, memory_order_acquire
            ) != 0U) {
            return LOCALMOTION_STATUS_CLOSED;
        }
        localmotion_cpu_relax();
    }

    while (atomic_load_explicit(
        &mutable_record->acknowledgement_sequence, memory_order_acquire
    ) < sequence) {
        const LocalMotionStatus status =
            localmotion_failure_status(runtime);
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
        if (atomic_load_explicit(
                &runtime->worker_stop, memory_order_acquire
            ) != 0U) {
            return LOCALMOTION_STATUS_CLOSED;
        }
        localmotion_cpu_relax();
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_after_task_record(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record,
    LocalMotionBackendStream compute_stream
) {
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    LocalMotionEventLease *task_completion_event = NULL;
    LocalMotionActionBatch batch = {0};
    uint64_t failure_object_id = LOCALMOTION_RUNTIME_NO_ID;
    uint64_t failure_allocation_id = LOCALMOTION_RUNTIME_NO_ID;
    LocalMotionFailureReason failure_reason =
        LOCALMOTION_FAILURE_REASON_TASK_BOUNDARY_REJECTED;

    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_validate_task_allocation_complete(runtime);
    }
    if (status == LOCALMOTION_STATUS_OK) {
        status = publish_mutations_locked(
            runtime, record, &failure_object_id, &failure_allocation_id
        );
    }
    const uint64_t retirement_count = status == LOCALMOTION_STATUS_OK
        ? count_task_retirements_locked(runtime, record->task_id)
        : 0U;
    if (status == LOCALMOTION_STATUS_OK &&
        (record->action_count != 0U || retirement_count != 0U || record->completion_required)) {
        status = record_task_completion_event(
            runtime, compute_stream, &task_completion_event
        );
        if (status == LOCALMOTION_STATUS_OK) {
            status = attach_task_retirements_locked(
                runtime, record->task_id, task_completion_event
            );
        }
        if (status == LOCALMOTION_STATUS_OK) {
            status = localmotion_task_publish_completion(record, task_completion_event);
        }
        if (status == LOCALMOTION_STATUS_OK) {
            status = instantiate_actions_locked(
                runtime,
                record,
                task_completion_event,
                &batch,
                &failure_object_id,
                &failure_allocation_id,
                &failure_reason
            );
        }
        if (status == LOCALMOTION_STATUS_OK) {
            publish_action_batch_locked(runtime, record, &batch);
            localmotion_notify_worker(runtime);
            status = await_worker_submission(runtime, record);
        }
    }
    if (status != LOCALMOTION_STATUS_OK) {
        if (task_completion_event != NULL) {
            discard_action_batch_locked(runtime, &batch);
        }
        localmotion_task_clear_pending_handoffs(record);
        localmotion_latch_failure_locked(
            runtime,
            status,
            failure_reason,
            failure_object_id,
            failure_allocation_id,
            0U
        );
        /*
         * Preserve causal retirement even when the first failure came from
         * an allocator callback inside this task. Such frees occur after the
         * failure is latched and otherwise have no completion source.
         */
        const LocalMotionStatus retirement_status =
            localmotion_publish_task_retirement_event(
                runtime, record->task_id, compute_stream
            );
        if (retirement_status != LOCALMOTION_STATUS_OK) {
            localmotion_latch_failure_locked(
                runtime,
                retirement_status,
                LOCALMOTION_FAILURE_REASON_RETIREMENT_PUBLICATION_REJECTED,
                LOCALMOTION_RUNTIME_NO_ID,
                LOCALMOTION_RUNTIME_NO_ID,
                0U
            );
        }
    }
    if (task_completion_event != NULL && localmotion_event_lease_release(
            runtime, task_completion_event
        ) != 0) {
        localmotion_latch_failure_locked(
            runtime,
            LOCALMOTION_STATUS_BACKEND_FAILURE,
            LOCALMOTION_FAILURE_REASON_EVENT_RELEASE_REJECTED,
            failure_object_id,
            failure_allocation_id,
            0U
        );
        if (status == LOCALMOTION_STATUS_OK) {
            status = LOCALMOTION_STATUS_BACKEND_FAILURE;
        }
    }
    localmotion_append_trace_event_locked(
        runtime,
        LOCALMOTION_TRACE_AFTER_TASK,
        record->task_id,
        failure_object_id,
        failure_allocation_id,
        0U,
        (uint64_t)status,
        record->action_count
    );
    localmotion_leave_task_scope(runtime);
    return status;
}
