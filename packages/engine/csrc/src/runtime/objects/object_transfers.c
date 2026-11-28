/* Handing an object to the caller, and reading where it is. */
#include "../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

LocalMotionStatus localmotion_object_transfer_to_caller(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *execution_pool,
    LocalMotionMemoryPool *spill_pool,
    LocalMotionObject *object,
    LocalMotionBackendStream consumer_stream,
    const void *required_pointer,
    uint64_t required_generation,
    uint64_t required_allocation_id,
    uint8_t validate_expected,
    LocalMotionAllocation *allocation
) {
    if (runtime == NULL || execution_pool == NULL || spill_pool == NULL ||
        object == NULL || allocation == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    uint64_t expected_allocation_id = LOCALMOTION_RUNTIME_NO_ID;
    uint64_t expected_generation = 0U;

    /*
     * Acquisition has already inserted a readiness-event wait into the
     * consumer stream.  Snapshot the exact generation without waiting for a
     * final fetch to complete on the dispatcher.
     */
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    pthread_mutex_lock(&object->lock);
    const LocalMotionObjectLocation *initial_execution =
        localmotion_object_location(object, execution_pool->pool_id);
    const int execution_available =
        object->residency == LOCALMOTION_OBJECT_EXECUTION_READY ||
        (object->residency == LOCALMOTION_OBJECT_FETCHING &&
         object->has_readiness_event);
    if (status == LOCALMOTION_STATUS_OK &&
        (!execution_available || initial_execution == NULL ||
         initial_execution->lease == NULL ||
         object->allocation_id == LOCALMOTION_RUNTIME_NO_ID)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status == LOCALMOTION_STATUS_OK && validate_expected &&
        (initial_execution->lease->pointer != required_pointer ||
         object->generation != required_generation ||
         object->allocation_id != required_allocation_id)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status == LOCALMOTION_STATUS_OK) {
        expected_allocation_id = object->allocation_id;
        expected_generation = object->generation;
    }
    pthread_mutex_unlock(&object->lock);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }

    status = localmotion_memory_pool_record_stream(
        runtime,
        execution_pool->pool_id,
        expected_allocation_id,
        consumer_stream
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }

    /* Commit ownership only if the snapshotted generation is still current. */
    status = localmotion_current_status_locked(runtime);
    pthread_mutex_lock(&object->lock);
    LocalMotionObjectLocation *execution = localmotion_object_location(
        object, execution_pool->pool_id
    );
    LocalMotionQueuedAction *settling_fetch = NULL;
    if (object->action_head != NULL &&
        object->action_head == object->action_tail &&
        object->action_head->kind == LOCALMOTION_RUNTIME_FETCH &&
        object->action_head->state == LOCALMOTION_ACTION_IN_FLIGHT &&
        ((object->residency == LOCALMOTION_OBJECT_FETCHING &&
          object->has_readiness_event &&
          object->action_head->completion_event == object->readiness_event) ||
         (object->residency == LOCALMOTION_OBJECT_EXECUTION_READY &&
          !object->has_readiness_event))) {
        settling_fetch = object->action_head;
    }
    const int ready_without_actions =
        object->residency == LOCALMOTION_OBJECT_EXECUTION_READY &&
        object->action_head == NULL && !object->has_readiness_event;
    if (status != LOCALMOTION_STATUS_OK ||
        atomic_load_explicit(&object->detached, memory_order_acquire) != 0U ||
        object->allocation_id != expected_allocation_id ||
        object->generation != expected_generation ||
        execution == NULL || execution->lease == NULL ||
        (!ready_without_actions && settling_fetch == NULL)) {
        status = status == LOCALMOTION_STATUS_OK
            ? LOCALMOTION_STATUS_INVALID_STATE
            : status;
        goto done_object;
    }

    localmotion_memory_pool_lock_foreground(execution_pool);
    LocalMotionMemoryLease *record = localmotion_find_lease(
        execution_pool, object->allocation_id
    );
    if (record == NULL || record->pointer == NULL || record->logical_freed ||
        !record->plan_owned) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done_allocation;
    }
    if (object->residency == LOCALMOTION_OBJECT_EXECUTION_READY &&
        localmotion_object_location(object, spill_pool->pool_id)->lease != NULL) {
        LocalMotionObjectLocation *spill = localmotion_object_location(
            object, spill_pool->pool_id
        );
        localmotion_memory_pool_lock_foreground(spill_pool);
        const int release_status = localmotion_memory_pool_release_lease_locked(
            spill->lease
        );
        if (release_status == 0 && spill->owns_lease) {
            localmotion_memory_pool_try_recycle_lease_record_locked(
                spill->lease
            );
        }
        localmotion_memory_pool_unlock_foreground(spill_pool);
        if (release_status != 0) {
            status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
            goto done_allocation;
        }
        spill->lease = NULL;
        spill->owns_lease = 0U;
        spill->current = 0U;
    }
    if (settling_fetch != NULL) {
        if (settling_fetch->caller_handoff_lease != NULL) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            goto done_allocation;
        }
    }
    record->framework_free_seen = 0;
    record->plan_owned = 0;
    record->bound_object = NULL;
    if (settling_fetch != NULL) {
        localmotion_memory_lease_retain(record);
        settling_fetch->caller_handoff_lease = record;
        settling_fetch->caller_handoff_generation = record->generation;
    }
    object->retired_generation = object->generation;
    object->retired_execution_pointer = record->pointer;
    object->allocation_id = LOCALMOTION_RUNTIME_NO_ID;
    execution->lease = NULL;
    execution->current = 0U;
    object->residency = LOCALMOTION_OBJECT_RELEASED;
    localmotion_append_allocation_event_locked(
        runtime,
        record,
        LOCALMOTION_ALLOCATION_PROMOTED,
        LOCALMOTION_ALLOCATION_CALLER_OWNED
    );
    *allocation = (LocalMotionAllocation){
        .pool_id = execution_pool->pool_id,
        .allocation_id = record->allocation_id,
        .generation = record->generation,
        .requested_bytes = record->requested_bytes,
        .charged_bytes = record->charged_bytes,
        .pointer = record->pointer,
    };

done_allocation:
    localmotion_memory_pool_unlock_foreground(execution_pool);

done_object:
    pthread_mutex_unlock(&object->lock);
    return status;
}

LocalMotionStatus localmotion_object_snapshot(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    LocalMotionObjectSnapshot *snapshot
) {
    if (runtime == NULL || snapshot == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionObject *object = localmotion_object_table_acquire(
        &runtime->objects, object_id
    );
    if (object == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    pthread_mutex_lock(&object->lock);
    /*
     * `LocalMotionObjectSnapshot` names two pools by role in its own shape --
     * `execution_version` and `spill_version` -- so this is where the snapshot's
     * promise, not the runtime's, fixes which pools those are. Pools themselves
     * carry no roles; a plan assigns them.
     */
    const LocalMotionObjectLocation *execution =
        localmotion_object_location(object, 0U);
    const LocalMotionObjectLocation *spill =
        localmotion_object_location(object, 1U);
    *snapshot = (LocalMotionObjectSnapshot){
        .object_id = object->object_id,
        .size_bytes = object->size_bytes,
        .generation = object->generation,
        .allocation_id = object->allocation_id,
        .authoritative_version = object->authoritative_version,
        .execution_version = execution == NULL ? 0U : execution->version,
        .spill_version = spill == NULL ? 0U : spill->version,
        .residency = object->residency,
        .spill_current = spill == NULL ? 0U : spill->current,
        .has_spill_lease = spill != NULL && spill->lease != NULL,
        .execution_pointer = execution == NULL || execution->lease == NULL
            ? NULL : execution->lease->pointer,
        .spill_pointer = spill == NULL || spill->lease == NULL
            ? NULL : spill->lease->pointer,
        .retired_generation = object->retired_generation,
        .retired_execution_pointer = object->retired_execution_pointer,
    };
    pthread_mutex_unlock(&object->lock);
    localmotion_object_release(object);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_object_location_snapshot(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    LocalMotionObjectLocationSnapshot *snapshot
) {
    if (runtime == NULL || snapshot == NULL ||
        localmotion_runtime_pool(runtime, pool_id) == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionObject *object = localmotion_object_table_acquire(
        &runtime->objects, object_id
    );
    if (object == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    pthread_mutex_lock(&object->lock);
    const LocalMotionObjectLocation *location = localmotion_object_location(
        object, pool_id
    );
    const LocalMotionMemoryLease *lease = location == NULL
        ? NULL : location->lease;
    *snapshot = (LocalMotionObjectLocationSnapshot){
        .object_id = object->object_id,
        .size_bytes = localmotion_object_pool_bytes(
            object, localmotion_runtime_pool(runtime, pool_id)
        ),
        .authoritative_version = object->authoritative_version,
        .version = location == NULL ? 0U : location->version,
        .allocation_id = lease == NULL ? 0U : lease->allocation_id,
        .generation = lease == NULL ? 0U : lease->generation,
        .pool_id = pool_id,
        .current = location == NULL ? 0U : location->current,
        .has_lease = lease != NULL,
        .pointer = lease == NULL ? NULL : lease->pointer,
    };
    pthread_mutex_unlock(&object->lock);
    localmotion_object_release(object);
    return LOCALMOTION_STATUS_OK;
}
