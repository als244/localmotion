/* The memory behind an object, bound and rebound. */
#include "../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

LocalMotionStatus localmotion_object_bind_allocation(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionObject *object,
    const void *pointer,
    const LocalMotionTaskRecord *task,
    LocalMotionObjectBinding *binding
) {
    if (runtime == NULL || pool == NULL || object == NULL || pointer == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_failure_status(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }

    /* Snapshot the directly retained prior owner before taking object locks. */
    localmotion_memory_pool_lock_foreground(pool);
    LocalMotionMemoryLease *allocation =
        localmotion_find_lease_by_pointer(pool, pointer);
    LocalMotionObject *previous_owner = allocation == NULL
        ? NULL : allocation->bound_object;
    localmotion_memory_pool_unlock_foreground(pool);

    LocalMotionObject *first = object;
    LocalMotionObject *second = previous_owner;
    if (second != NULL && (uintptr_t)second < (uintptr_t)first) {
        first = previous_owner;
        second = object;
    }
    pthread_mutex_lock(&first->lock);
    if (second != NULL && second != first) {
        pthread_mutex_lock(&second->lock);
    }
    localmotion_memory_pool_lock_foreground(pool);
    allocation = localmotion_find_lease_by_pointer(pool, pointer);
    LocalMotionObjectLocation *location = localmotion_object_location(
        object, pool->pool_id
    );
    status = localmotion_failure_status(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if (location == NULL || allocation == NULL || allocation->logical_freed ||
        allocation->pointer == NULL || object->allocation_id !=
            LOCALMOTION_RUNTIME_NO_ID ||
        allocation->requested_bytes < object->size_bytes ||
        allocation->bound_object != previous_owner) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    LocalMotionQueuedAction *handoff_action = previous_owner == NULL
        ? NULL : localmotion_task_release_action(task, previous_owner);
    const uint64_t task_id = localmotion_current_task_id(runtime);
    if (previous_owner != NULL &&
        (previous_owner == object ||
         previous_owner->allocation_id != allocation->allocation_id ||
         task == NULL || task->task_id != task_id ||
         handoff_action == NULL || handoff_action->active ||
         handoff_action->handoff_lease != NULL ||
         (previous_owner->residency != LOCALMOTION_OBJECT_EXECUTION_READY &&
          previous_owner->residency != LOCALMOTION_OBJECT_FETCHING))) {
        status = LOCALMOTION_STATUS_PLAN_VIOLATION;
        goto done;
    }
    allocation->plan_owned = 1;
    allocation->ever_plan_owned = 1;
    localmotion_append_allocation_event_locked(
        runtime,
        allocation,
        LOCALMOTION_ALLOCATION_PROMOTED,
        LOCALMOTION_ALLOCATION_PLANNED_OBJECT
    );
    if (localmotion_failure_status(runtime) != LOCALMOTION_STATUS_OK) {
        status = localmotion_failure_status(runtime);
        goto done;
    }
    if (previous_owner != NULL) {
        handoff_action->handoff_lease = allocation;
        handoff_action->handoff_generation = allocation->generation;
    }
    object->allocation_id = allocation->allocation_id;
    location->lease = allocation;
    location->current = 1U;
    allocation->bound_object = object;
    object->generation = allocation->generation;
    location->version = object->authoritative_version;
    object->residency = LOCALMOTION_OBJECT_EXECUTION_READY;
    if (binding != NULL) {
        *binding = (LocalMotionObjectBinding){
            .object_id = object->object_id,
            .generation = object->generation,
            .allocation_id = object->allocation_id,
            .authoritative_version = object->authoritative_version,
            .pointer = allocation->pointer,
        };
    }

done:
    localmotion_memory_pool_unlock_foreground(pool);
    if (second != NULL && second != first) {
        pthread_mutex_unlock(&second->lock);
    }
    pthread_mutex_unlock(&first->lock);
    return status;
}

LocalMotionStatus localmotion_plan_publish_initial_allocation(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    const void *pointer,
    LocalMotionObjectBinding *binding
) {
    if (plan == NULL || pointer == NULL || binding == NULL ||
        plan->runtime == NULL || plan->execution_pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionObject *object = localmotion_plan_object_acquire(
        plan, plan_object_id, NULL
    );
    if (object == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    const LocalMotionStatus status = localmotion_object_bind_allocation(
        plan->runtime,
        plan->execution_pool,
        object,
        pointer,
        NULL,
        binding
    );
    localmotion_object_release(object);
    return status;
}

LocalMotionStatus localmotion_object_replace_allocation(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionObject *object,
    const void *pointer,
    LocalMotionObjectBinding *binding
) {
    if (runtime == NULL || pool == NULL || object == NULL || pointer == NULL ||
        binding == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t task_id = localmotion_current_task_id(runtime);
    if (task_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }

    LocalMotionEventLease *retired_readiness = NULL;
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    pthread_mutex_lock(&object->lock);
    localmotion_memory_pool_lock_foreground(pool);
    LocalMotionMemoryLease *replacement =
        localmotion_find_lease_by_pointer(pool, pointer);
    LocalMotionObjectLocation *location = localmotion_object_location(
        object, pool->pool_id
    );
    LocalMotionMemoryLease *prior = location == NULL ? NULL : location->lease;
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if ((object->residency != LOCALMOTION_OBJECT_EXECUTION_READY &&
         object->residency != LOCALMOTION_OBJECT_FETCHING) ||
        prior == NULL || prior->pointer == NULL || prior->logical_freed ||
        prior->allocation_id != object->allocation_id ||
        prior->generation != object->generation || replacement == NULL ||
        replacement == prior || replacement->pointer == NULL ||
        replacement->logical_freed || replacement->plan_owned ||
        replacement->bound_object != NULL ||
        replacement->requested_bytes < object->size_bytes) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }

    replacement->plan_owned = 1;
    replacement->ever_plan_owned = 1;
    replacement->bound_object = object;
    replacement->state = LOCALMOTION_LEASE_IN_USE;
    localmotion_append_allocation_event_locked(
        runtime,
        replacement,
        LOCALMOTION_ALLOCATION_PROMOTED,
        LOCALMOTION_ALLOCATION_PLANNED_OBJECT
    );
    if (localmotion_failure_status(runtime) != LOCALMOTION_STATUS_OK) {
        status = localmotion_failure_status(runtime);
        replacement->plan_owned = 0;
        replacement->ever_plan_owned = 0;
        replacement->bound_object = NULL;
        goto done;
    }

    object->retired_generation = object->generation;
    object->retired_execution_pointer = prior->pointer;
    prior->bound_object = NULL;
    prior->release_task_id = task_id;
    prior->logical_freed = 1;
    if (localmotion_memory_pool_begin_retirement_locked(
            prior, NULL, 1
        ) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (localmotion_track_task_retirement(runtime, prior) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    localmotion_append_allocation_event_locked(
        runtime,
        prior,
        LOCALMOTION_ALLOCATION_LOGICAL_FREED,
        LOCALMOTION_ALLOCATION_PLANNED_OBJECT
    );
    (void)atomic_fetch_add_explicit(
        &runtime->pending_retirements, 1U, memory_order_acq_rel
    );
    (void)atomic_fetch_add_explicit(
        &prior->pool->pending_retirements, 1U, memory_order_acq_rel
    );

    location->lease = replacement;
    location->version = object->authoritative_version;
    location->current = 1U;
    object->allocation_id = replacement->allocation_id;
    object->generation = replacement->generation;
    object->residency = LOCALMOTION_OBJECT_EXECUTION_READY;
    if (object->has_readiness_event) {
        retired_readiness = object->readiness_event;
        object->readiness_event = NULL;
        object->has_readiness_event = 0U;
    }
    *binding = (LocalMotionObjectBinding){
        .object_id = object->object_id,
        .generation = object->generation,
        .allocation_id = object->allocation_id,
        .authoritative_version = object->authoritative_version,
        .pointer = replacement->pointer,
    };

done:
    localmotion_memory_pool_unlock_foreground(pool);
    pthread_mutex_unlock(&object->lock);
    if (retired_readiness != NULL &&
        localmotion_event_lease_release(runtime, retired_readiness) != 0 &&
        status == LOCALMOTION_STATUS_OK) {
        status = LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return status;
}

LocalMotionStatus localmotion_task_publish_allocation(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    uint32_t publication_ordinal,
    const void *pointer,
    LocalMotionObjectBinding *binding
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL || pointer == NULL || binding == NULL ||
        record->plan_owner == NULL || record->plan_owner->runtime != runtime ||
        publication_ordinal >= record->publication_count) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (localmotion_current_plan(runtime) != record->plan_owner ||
        localmotion_current_task_id(runtime) != record->task_id) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    const LocalMotionTaskPublication *publication =
        &record->publications[publication_ordinal];
    if (publication->kind == LOCALMOTION_TASK_PUBLICATION_REPLACE) {
        return localmotion_object_replace_allocation(
            runtime,
            record->plan_owner->execution_pool,
            publication->object,
            pointer,
            binding
        );
    }
    return localmotion_object_bind_allocation(
        runtime,
        record->plan_owner->execution_pool,
        publication->object,
        pointer,
        record,
        binding
    );
}

LocalMotionStatus localmotion_task_validate_replacement_binding(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    uint32_t publication_ordinal,
    const void *retired_pointer,
    const void *successor_pointer
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL || retired_pointer == NULL ||
        successor_pointer == NULL ||
        record->plan_owner == NULL || record->plan_owner->runtime != runtime ||
        publication_ordinal >= record->publication_count ||
        record->publications[publication_ordinal].kind !=
            LOCALMOTION_TASK_PUBLICATION_REPLACE) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (localmotion_current_plan(runtime) != record->plan_owner ||
        localmotion_current_task_id(runtime) != record->task_id) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionObject *object = record->publications[publication_ordinal].object;
    pthread_mutex_lock(&object->lock);
    const LocalMotionObjectLocation *location = localmotion_object_location(
        object, record->plan_owner->execution_pool->pool_id
    );
    const int matches = location != NULL && location->lease != NULL &&
        location->lease->pointer == successor_pointer &&
        location->lease->generation == object->generation &&
        object->retired_execution_pointer == retired_pointer;
    pthread_mutex_unlock(&object->lock);
    return matches
        ? LOCALMOTION_STATUS_OK
        : LOCALMOTION_STATUS_INVALID_STATE;
}
