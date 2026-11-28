/* The free callback: what a retirement waits on before it lands. */
#include "internal.h"

LocalMotionStatus localmotion_publish_task_retirement_event(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionBackendStream stream
) {
    LocalMotionMemoryPool *pool = localmotion_current_allocation_pool(runtime);
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    uint64_t count = 0U;
    localmotion_memory_pool_lock_foreground(pool);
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
    localmotion_memory_pool_unlock_foreground(pool);
    if (count == 0U) {
        return LOCALMOTION_STATUS_OK;
    }
    LocalMotionEventLease *task_completion_event = NULL;
    const LocalMotionStatus event_status =
        localmotion_event_lease_create_locked(runtime, &task_completion_event);
    if (event_status != LOCALMOTION_STATUS_OK ||
        runtime->backend.record_event(
            runtime->backend.state,
            task_completion_event->event,
            stream
        ) != 0 || localmotion_completion_submit(
            runtime,
            stream,
            task_completion_event,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID
        ) != LOCALMOTION_STATUS_OK) {
        if (task_completion_event != NULL) {
            (void)localmotion_event_lease_release(
                runtime, task_completion_event
            );
        }
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    localmotion_memory_pool_lock_foreground(pool);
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
        const LocalMotionStatus enqueue_status =
            localmotion_retirement_enqueue_locked(runtime, allocation);
        if (enqueue_status != LOCALMOTION_STATUS_OK) {
            status = enqueue_status;
            break;
        }
    }
    localmotion_memory_pool_unlock_foreground(pool);
    (void)localmotion_event_lease_release(runtime, task_completion_event);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    return LOCALMOTION_STATUS_OK;
}

static LocalMotionStatus release_requirement_events(
    LocalMotionRuntime *runtime,
    LocalMotionLeaseUseRecord *requirements
) {
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    for (LocalMotionLeaseUseRecord *requirement = requirements;
         requirement != NULL; requirement = requirement->next) {
        if (requirement->event != NULL) {
            if (localmotion_event_lease_release(
                    runtime, requirement->event
                ) != 0) {
                status = LOCALMOTION_STATUS_BACKEND_FAILURE;
                continue;
            }
            requirement->event = NULL;
        }
    }
    return status;
}

static LocalMotionStatus record_retirement_requirements(
    LocalMotionRuntime *runtime,
    LocalMotionLeaseUseRecord *requirements,
    uint64_t allocation_id
) {
    for (LocalMotionLeaseUseRecord *requirement = requirements;
         requirement != NULL; requirement = requirement->next) {
        LocalMotionStatus status =
            localmotion_event_lease_create_locked(
                runtime, &requirement->event
            );
        if (status == LOCALMOTION_STATUS_OK &&
            runtime->backend.record_event(
                runtime->backend.state,
                requirement->event->event,
                requirement->stream
            ) != 0) {
            status = LOCALMOTION_STATUS_BACKEND_FAILURE;
        }
        if (status == LOCALMOTION_STATUS_OK) {
            status = localmotion_completion_submit(
                runtime,
                requirement->stream,
                requirement->event,
                LOCALMOTION_RUNTIME_NO_ID,
                allocation_id
            );
        }
        if (status != LOCALMOTION_STATUS_OK) {
            const LocalMotionStatus release_status =
                release_requirement_events(runtime, requirements);
            return release_status == LOCALMOTION_STATUS_OK
                ? status : release_status;
        }
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_memory_pool_free(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t allocation_id,
    LocalMotionBackendStream stream
) {
    LocalMotionMemoryPool *pool = localmotion_runtime_pool(runtime, pool_id);
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    localmotion_memory_pool_lock_foreground(pool);
    LocalMotionMemoryLease *allocation = localmotion_find_lease(
        pool, allocation_id
    );
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    if (allocation == NULL) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (allocation->logical_freed) {
        if (allocation->ever_plan_owned && !allocation->framework_free_seen) {
            allocation->framework_free_seen = 1;
            localmotion_allocations_unindex_allocation_pointer_locked(pool, allocation);
            localmotion_allocations_unindex_allocation_id_locked(pool, allocation);
            localmotion_memory_pool_try_recycle_lease_record_locked(allocation);
            goto done;
        }
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (allocation->plan_owned) {
        if (allocation->framework_free_seen) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            goto done;
        }
        allocation->framework_free_seen = 1;
        goto done;
    }
    if (allocation->ever_plan_owned) {
        if (allocation->framework_free_seen) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            goto done;
        }
        allocation->framework_free_seen = 1;
    }
    if (localmotion_allocations_append_lease_use_locked(allocation, stream) != 0) {
        status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        goto done;
    }
    const uint64_t task_id = localmotion_current_task_id(runtime);
    const int task_local_same_stream =
        task_id != LOCALMOTION_RUNTIME_NO_ID &&
        allocation->uses != NULL &&
        allocation->uses->next == NULL &&
        localmotion_allocations_stream_equal(allocation->uses->stream, stream);
    if (task_local_same_stream) {
        status = localmotion_release_task_allocation(
            runtime,
            allocation->origin_task_id,
            allocation->origin_task_invocation,
            allocation->origin_task_allocation_ordinal,
            allocation->origin_task_allocation_is_scratch,
            allocation->requested_bytes,
            allocation->charged_bytes,
            allocation->alignment_bytes
        );
        if (status != LOCALMOTION_STATUS_OK) {
            goto done;
        }
        allocation->release_task_id = task_id;
        allocation->logical_freed = 1;
        if (localmotion_memory_pool_begin_retirement_locked(
                allocation, NULL, 1
            ) != 0) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            goto done;
        }
        localmotion_allocations_index_reusable_locked(pool, allocation);
        if (localmotion_track_task_retirement(runtime, allocation) != 0) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            goto done;
        }
        localmotion_append_allocation_event_locked(
            runtime,
            allocation,
            LOCALMOTION_ALLOCATION_LOGICAL_FREED,
            LOCALMOTION_ALLOCATION_ANONYMOUS
        );
        (void)atomic_fetch_add_explicit(
            &runtime->pending_retirements, 1U, memory_order_release
        );
        (void)atomic_fetch_add_explicit(
            &pool->pending_retirements, 1U, memory_order_release
        );
        if (localmotion_failure_status(runtime) != LOCALMOTION_STATUS_OK) {
            status = localmotion_failure_status(runtime);
        }
        goto done;
    }
    const uint64_t generation = allocation->generation;
    status = localmotion_release_task_allocation(
        runtime,
        allocation->origin_task_id,
        allocation->origin_task_invocation,
        allocation->origin_task_allocation_ordinal,
        allocation->origin_task_allocation_is_scratch,
        allocation->requested_bytes,
        allocation->charged_bytes,
        allocation->alignment_bytes
    );
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    allocation->release_task_id = task_id;
    allocation->logical_freed = 1;
    if (localmotion_memory_pool_begin_retirement_locked(
            allocation, NULL, 0
        ) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    allocation->retirement_preparing = 1U;
    localmotion_append_allocation_event_locked(
        runtime,
        allocation,
        LOCALMOTION_ALLOCATION_LOGICAL_FREED,
        LOCALMOTION_ALLOCATION_ANONYMOUS
    );
    (void)atomic_fetch_add_explicit(
        &runtime->pending_retirements, 1U, memory_order_release
    );
    (void)atomic_fetch_add_explicit(
        &pool->pending_retirements, 1U, memory_order_release
    );
    LocalMotionLeaseUseRecord *requirements = allocation->uses;
    localmotion_memory_pool_unlock_foreground(pool);

    status = record_retirement_requirements(
        runtime, requirements, allocation_id
    );

    localmotion_memory_pool_lock_foreground(pool);
    allocation = localmotion_find_lease(pool, allocation_id);
    if (allocation == NULL || allocation->generation != generation ||
        !allocation->retirement_preparing) {
        localmotion_memory_pool_unlock_foreground(pool);
        const LocalMotionStatus release_status =
            release_requirement_events(runtime, requirements);
        localmotion_memory_pool_lock_foreground(pool);
        if (status == LOCALMOTION_STATUS_OK) {
            status = release_status == LOCALMOTION_STATUS_OK
                ? LOCALMOTION_STATUS_INVALID_STATE : release_status;
        }
    } else {
        allocation->retirement_requirements =
            status == LOCALMOTION_STATUS_OK ? requirements : NULL;
        allocation->retirement_preparing = 0U;
        if (status == LOCALMOTION_STATUS_OK) {
            localmotion_allocations_index_reusable_locked(pool, allocation);
            status = localmotion_retirement_enqueue_locked(
                runtime, allocation
            );
        }
    }
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_latch_failure_locked(
            runtime,
            status,
            LOCALMOTION_FAILURE_REASON_RETIREMENT_ENQUEUE_REJECTED,
            LOCALMOTION_RUNTIME_NO_ID,
            allocation_id,
            0U
        );
    }
    if (localmotion_failure_status(runtime) != LOCALMOTION_STATUS_OK) {
        status = localmotion_failure_status(runtime);
    }

done:
    localmotion_memory_pool_unlock_foreground(pool);
    return status;
}

void localmotion_finalize_aborted_task_retirements(
    LocalMotionRuntime *runtime,
    uint64_t task_id
) {
    if (runtime == NULL || task_id == LOCALMOTION_RUNTIME_NO_ID) {
        return;
    }
    LocalMotionMemoryPool *pool = localmotion_current_allocation_pool(runtime);
    if (pool == NULL) {
        return;
    }
    for (;;) {
        LocalMotionMemoryLease *allocation = NULL;
        LocalMotionLeaseUseRecord *requirements = NULL;
        uint64_t allocation_id = LOCALMOTION_RUNTIME_NO_ID;
        uint64_t generation = 0U;

        localmotion_memory_pool_lock_foreground(pool);
        for (allocation = localmotion_current_task_retirements(runtime);
             allocation != NULL;
             allocation = allocation->task_retirement_next) {
            if (!allocation->logical_freed || allocation->pointer == NULL ||
                allocation->release_task_id != task_id ||
                allocation->retirement_requirements != NULL ||
                allocation->retirement_event != NULL ||
                allocation->retirement_preparing) {
                continue;
            }
            allocation->retirement_preparing = 1U;
            allocation->causal_dependency_expected = 0U;
            requirements = allocation->uses;
            allocation_id = allocation->allocation_id;
            generation = allocation->generation;
            localmotion_memory_lease_retain(allocation);
            break;
        }
        localmotion_memory_pool_unlock_foreground(pool);
        if (allocation == NULL) {
            return;
        }

        LocalMotionStatus status = record_retirement_requirements(
            runtime, requirements, allocation_id
        );
        localmotion_memory_pool_lock_foreground(pool);
        const int unchanged = allocation->pool == pool &&
            allocation->generation == generation &&
            allocation->retirement_preparing;
        if (unchanged) {
            allocation->retirement_preparing = 0U;
            if (status == LOCALMOTION_STATUS_OK) {
                allocation->retirement_requirements = requirements;
                status = localmotion_retirement_enqueue_locked(
                    runtime, allocation
                );
            }
        }
        localmotion_memory_pool_unlock_foreground(pool);
        if (!unchanged && status == LOCALMOTION_STATUS_OK) {
            status = release_requirement_events(runtime, requirements);
            if (status == LOCALMOTION_STATUS_OK) {
                status = LOCALMOTION_STATUS_INVALID_STATE;
            }
        }
        localmotion_memory_lease_release(allocation);
        if (status != LOCALMOTION_STATUS_OK) {
            localmotion_latch_task_failure(
                runtime,
                status,
                LOCALMOTION_FAILURE_REASON_LEASE_RELEASE_REJECTED,
                task_id,
                LOCALMOTION_RUNTIME_NO_ID,
                allocation_id,
                0U
            );
            return;
        }
    }
}
