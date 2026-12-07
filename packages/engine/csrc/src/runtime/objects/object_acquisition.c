#include "../internal.h"

#include <stdlib.h>

static void destroy_acquisition(
    LocalMotionObjectAcquisitionRecord *record
) {
    if (record == NULL) {
        return;
    }
    for (uint32_t index = 0U; index < record->object_count; ++index) {
        localmotion_object_release(record->objects[index]);
    }
    free(record->objects);
    free(record->unique_objects);
    free(record->object_unique_indices);
    free(record->unique_first_positions);
    free(record);
}

void localmotion_object_acquisitions_clear(LocalMotionPlan *plan) {
    if (plan == NULL) {
        return;
    }
    LocalMotionObjectAcquisitionRecord *record = plan->object_acquisitions;
    plan->object_acquisitions = NULL;
    while (record != NULL) {
        LocalMotionObjectAcquisitionRecord *next = record->ownership_next;
        destroy_acquisition(record);
        record = next;
    }
}

LocalMotionStatus localmotion_plan_admit_object_acquisition(
    LocalMotionPlan *plan,
    const uint64_t *object_ids,
    uint32_t object_count,
    const LocalMotionObjectAcquisitionHandle **handle
) {
    if (plan == NULL || handle == NULL ||
        (object_count != 0U && object_ids == NULL)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *handle = NULL;
    pthread_mutex_lock(&plan->lifecycle_lock);
    if (atomic_load_explicit(&plan->closing, memory_order_acquire) != 0U ||
        atomic_load_explicit(&plan->closed, memory_order_acquire) != 0U) {
        pthread_mutex_unlock(&plan->lifecycle_lock);
        return LOCALMOTION_STATUS_CLOSED;
    }
    LocalMotionObjectAcquisitionRecord *record = calloc(1U, sizeof(*record));
    if (record == NULL) {
        pthread_mutex_unlock(&plan->lifecycle_lock);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    record->plan_owner = plan;
    record->object_count = object_count;
    if (object_count != 0U) {
        record->objects = calloc(object_count, sizeof(*record->objects));
        record->unique_objects = calloc(
            object_count, sizeof(*record->unique_objects)
        );
        record->object_unique_indices = calloc(
            object_count, sizeof(*record->object_unique_indices)
        );
        record->unique_first_positions = calloc(
            object_count, sizeof(*record->unique_first_positions)
        );
    }
    if (object_count != 0U &&
        (record->objects == NULL || record->unique_objects == NULL ||
         record->object_unique_indices == NULL ||
         record->unique_first_positions == NULL)) {
        destroy_acquisition(record);
        pthread_mutex_unlock(&plan->lifecycle_lock);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    for (uint32_t index = 0U; index < object_count; ++index) {
        LocalMotionObject *object = localmotion_plan_object_acquire(
            plan, object_ids[index], NULL
        );
        if (object == NULL) {
            record->object_count = index;
            destroy_acquisition(record);
            pthread_mutex_unlock(&plan->lifecycle_lock);
            return LOCALMOTION_STATUS_INVALID_STATE;
        }
        record->objects[index] = object;
        uint32_t unique_index = record->unique_object_count;
        for (uint32_t prior = 0U;
             prior < record->unique_object_count; ++prior) {
            if (record->unique_objects[prior] == object) {
                unique_index = prior;
                break;
            }
        }
        if (unique_index == record->unique_object_count) {
            record->unique_objects[unique_index] = object;
            record->unique_first_positions[unique_index] = index;
            ++record->unique_object_count;
        }
        record->object_unique_indices[index] = unique_index;
    }
    record->ownership_next = plan->object_acquisitions;
    plan->object_acquisitions = record;
    *handle = record;
    pthread_mutex_unlock(&plan->lifecycle_lock);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_object_wait_for_fetch_submission(
    const LocalMotionObject *object
) {
    if (!localmotion_object_has_unpublished_fetch(object)) {
        return LOCALMOTION_STATUS_OK;
    }
    do {
        const LocalMotionStatus status =
            localmotion_current_status_locked(object->runtime);
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
        localmotion_cpu_relax();
    } while (localmotion_object_has_unpublished_fetch(object));
    return localmotion_current_status_locked(object->runtime);
}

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
) {
    if (runtime == NULL || plan == NULL || plan->runtime != runtime ||
        (object_count != 0U &&
         (unique_objects == NULL || object_unique_indices == NULL ||
          unique_first_positions == NULL || bindings == NULL)) ||
        binding_capacity < object_count) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    for (uint32_t index = 0U;
         status == LOCALMOTION_STATUS_OK && index < unique_object_count;
         ++index) {
        LocalMotionObject *object = unique_objects[index];
        pthread_mutex_lock(&object->lock);
        while (localmotion_object_has_unpublished_fetch(object)) {
            const uint64_t prior_allocation = object->allocation_id;
            pthread_mutex_unlock(&object->lock);
            localmotion_append_trace_event_locked(
                runtime, LOCALMOTION_TRACE_READINESS_WAIT, trace_task_id,
                object->object_id, prior_allocation, object->size_bytes, 0U,
                atomic_load_explicit(&runtime->actions.count, memory_order_acquire)
            );
            status = localmotion_object_wait_for_fetch_submission(object);
            if (status != LOCALMOTION_STATUS_OK) {
                return status;
            }
            pthread_mutex_lock(&object->lock);
        }
        const uint64_t object_id = object->object_id;
        const uint64_t allocation_id = object->allocation_id;
        const uint64_t size_bytes = object->size_bytes;
        LocalMotionMemoryLease *lease =
            localmotion_plan_execution_location(plan, object)->lease;
        if ((object->residency != LOCALMOTION_OBJECT_EXECUTION_READY &&
             object->residency != LOCALMOTION_OBJECT_FETCHING) ||
            lease == NULL || lease->pointer == NULL ||
            lease->allocation_id != allocation_id ||
            lease->generation != object->generation ||
            localmotion_plan_execution_location(plan, object)->version !=
                object->authoritative_version) {
            pthread_mutex_unlock(&object->lock);
            localmotion_latch_failure_locked(
                runtime,
                LOCALMOTION_STATUS_PLAN_VIOLATION,
                LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                object_id,
                allocation_id,
                size_bytes
            );
            return LOCALMOTION_STATUS_PLAN_VIOLATION;
        }
        LocalMotionEventLease *readiness_event = NULL;
        if (object->residency == LOCALMOTION_OBJECT_FETCHING) {
            if (!object->has_readiness_event) {
                pthread_mutex_unlock(&object->lock);
                localmotion_latch_failure_locked(
                    runtime,
                    LOCALMOTION_STATUS_BACKEND_FAILURE,
                    LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
                    object_id,
                    allocation_id,
                    size_bytes
                );
                return LOCALMOTION_STATUS_BACKEND_FAILURE;
            }
            readiness_event = object->readiness_event;
            localmotion_event_lease_retain(readiness_event);
        }
        const LocalMotionObjectBinding snapshot = {
            .object_id = object_id,
            .generation = object->generation,
            .allocation_id = allocation_id,
            .authoritative_version = object->authoritative_version,
            .pointer = lease->pointer,
        };
        bindings[unique_first_positions[index]] = snapshot;
        pthread_mutex_unlock(&object->lock);

        if (readiness_event != NULL) {
            if (runtime->backend.wait_event(
                    runtime->backend.state,
                    consumer_stream,
                    readiness_event->event
                ) != 0) {
                (void)localmotion_event_lease_release(
                    runtime, readiness_event
                );
                localmotion_latch_failure_locked(
                    runtime,
                    LOCALMOTION_STATUS_BACKEND_FAILURE,
                    LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
                    object_id,
                    allocation_id,
                    size_bytes
                );
                return LOCALMOTION_STATUS_BACKEND_FAILURE;
            }
            const uint64_t wait_count = atomic_fetch_add_explicit(
                &runtime->wait_events_inserted, 1U, memory_order_acq_rel
            ) + 1U;
            localmotion_append_trace_event_locked(
                runtime,
                LOCALMOTION_TRACE_READINESS_WAIT,
                trace_task_id,
                object_id,
                allocation_id,
                size_bytes,
                1U,
                wait_count
            );
            (void)localmotion_event_lease_release(runtime, readiness_event);
        }
    }
    for (uint32_t position = 0U;
         status == LOCALMOTION_STATUS_OK && position < object_count;
         ++position) {
        const uint32_t first_position = unique_first_positions[
            object_unique_indices[position]
        ];
        bindings[position] = bindings[first_position];
    }
    return status;
}

LocalMotionStatus localmotion_acquire_objects_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectAcquisitionHandle *handle,
    uint64_t consumer_stream_handle,
    LocalMotionObjectBinding *bindings,
    uint32_t binding_capacity
) {
    const LocalMotionObjectAcquisitionRecord *record = handle;
    if (runtime == NULL || record == NULL || record->plan_owner == NULL ||
        record->plan_owner->runtime != runtime) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    /* As above: the caller's name for the stream, resolved by the backend. */
    const LocalMotionBackendStream consumer_stream =
        runtime->backend.resolve_stream(runtime->backend.state, consumer_stream_handle);
    return localmotion_acquire_object_bindings(
        runtime,
        record->plan_owner,
        LOCALMOTION_RUNTIME_NO_ID,
        record->unique_objects,
        record->unique_object_count,
        record->object_unique_indices,
        record->unique_first_positions,
        record->object_count,
        consumer_stream,
        bindings,
        binding_capacity
    );
}

LocalMotionStatus localmotion_transfer_acquired_object_to_caller(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectAcquisitionHandle *handle,
    uint32_t object_ordinal,
    LocalMotionBackendStream consumer_stream,
    const void *expected_pointer,
    uint64_t expected_generation,
    uint64_t expected_allocation_id,
    LocalMotionAllocation *allocation
) {
    const LocalMotionObjectAcquisitionRecord *record = handle;
    if (runtime == NULL || record == NULL || record->plan_owner == NULL ||
        record->plan_owner->runtime != runtime || allocation == NULL ||
        object_ordinal >= record->object_count || expected_pointer == NULL ||
        expected_allocation_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    return localmotion_object_transfer_to_caller(
        runtime,
        record->plan_owner->execution_pool,
        record->plan_owner->spill_pool,
        record->objects[object_ordinal],
        consumer_stream,
        expected_pointer,
        expected_generation,
        expected_allocation_id,
        1U,
        allocation
    );
}
