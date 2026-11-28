/* Who holds an object, and when its residency is released. */
#include "../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

LocalMotionStatus localmotion_object_handle_acquire(
    LocalMotionRuntime *runtime,
    uint64_t runtime_object_id,
    LocalMotionObjectHandle **output
) {
    if (runtime == NULL || output == NULL ||
        runtime_object_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *output = NULL;
    if (atomic_load_explicit(&runtime->closing, memory_order_acquire) != 0U) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    LocalMotionObject *object = localmotion_object_table_acquire(
        &runtime->objects, runtime_object_id
    );
    if (object == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionObjectHandle *handle = malloc(sizeof(*handle));
    if (handle == NULL) {
        localmotion_object_release(object);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    const LocalMotionStatus retain_status =
        localmotion_object_owner_retain(object);
    localmotion_object_release(object);
    if (retain_status != LOCALMOTION_STATUS_OK) {
        free(handle);
        return retain_status;
    }
    *handle = (LocalMotionObjectHandle){
        .runtime = runtime,
        .object = object,
    };
    *output = handle;
    return LOCALMOTION_STATUS_OK;
}

static LocalMotionStatus release_object_residency(
    LocalMotionObject *object,
    uint64_t expected_generation,
    uint8_t validate_generation
) {
    LocalMotionRuntime *runtime = object->runtime;
    if (runtime == NULL || atomic_load_explicit(
            &runtime->closing, memory_order_acquire
        ) != 0U) {
        return LOCALMOTION_STATUS_OK;
    }

    LocalMotionEventLease *readiness_event = NULL;
    pthread_mutex_lock(&runtime->mutex);
    pthread_mutex_lock(&object->lock);
    if ((validate_generation && object->generation != expected_generation) ||
        object->action_head != NULL || object->action_tail != NULL ||
        localmotion_object_has_unpublished_fetch_locked(object) ||
        object->residency == LOCALMOTION_OBJECT_FETCHING ||
        object->residency == LOCALMOTION_OBJECT_EVICTING) {
        pthread_mutex_unlock(&object->lock);
        pthread_mutex_unlock(&runtime->mutex);
        return LOCALMOTION_STATUS_INVALID_STATE;
    }

    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    for (uint32_t pool_id = 0U;
         pool_id < object->location_count &&
             status == LOCALMOTION_STATUS_OK;
         ++pool_id) {
        LocalMotionObjectLocation *location = localmotion_object_location(
            object, pool_id
        );
        LocalMotionMemoryLease *lease = location->lease;
        if (lease == NULL) {
            continue;
        }
        LocalMotionMemoryPool *pool = lease->pool;
        if (pool == NULL || pool->pool_id != pool_id) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            break;
        }
        localmotion_memory_pool_lock_foreground(pool);
        const int is_execution_generation =
            object->allocation_id != LOCALMOTION_RUNTIME_NO_ID &&
            lease->allocation_id == object->allocation_id;
        if (is_execution_generation) {
            if (lease->logical_freed ||
                lease->bound_object != object) {
                status = LOCALMOTION_STATUS_INVALID_STATE;
            } else {
                lease->bound_object = NULL;
                lease->plan_owned = 0U;
                object->retired_generation = object->generation;
                object->retired_execution_pointer = lease->pointer;
                object->allocation_id = LOCALMOTION_RUNTIME_NO_ID;
                localmotion_release_lease_locked(runtime, lease);
                status = localmotion_failure_status(runtime);
            }
        } else if (localmotion_memory_pool_release_lease_locked(lease) != 0) {
            status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        }
        if (status == LOCALMOTION_STATUS_OK) {
            location->lease = NULL;
            location->version = 0U;
            location->current = 0U;
            if (location->owns_lease) {
                localmotion_memory_pool_try_recycle_lease_record_locked(
                    lease
                );
            }
            location->owns_lease = 0U;
        }
        localmotion_memory_pool_unlock_foreground(pool);
    }

    if (status == LOCALMOTION_STATUS_OK) {
        object->residency = LOCALMOTION_OBJECT_RELEASED;
        readiness_event = object->readiness_event;
        object->readiness_event = NULL;
        object->has_readiness_event = 0U;
    }
    pthread_mutex_unlock(&object->lock);
    pthread_mutex_unlock(&runtime->mutex);

    if (status == LOCALMOTION_STATUS_OK && readiness_event != NULL &&
        localmotion_event_lease_release(runtime, readiness_event) != 0) {
        status = LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return status;
}

LocalMotionStatus localmotion_object_owner_retain(
    LocalMotionObject *object
) {
    if (object == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    uint32_t owners = atomic_load_explicit(
        &object->owners, memory_order_acquire
    );
    while (owners != 0U && owners != UINT32_MAX) {
        if (atomic_compare_exchange_weak_explicit(
                &object->owners,
                &owners,
                owners + 1U,
                memory_order_acq_rel,
                memory_order_acquire
            )) {
            localmotion_object_retain(object);
            return LOCALMOTION_STATUS_OK;
        }
    }
    return LOCALMOTION_STATUS_INVALID_STATE;
}

LocalMotionStatus localmotion_object_owner_release(
    LocalMotionObject *object
) {
    if (object == NULL) {
        return LOCALMOTION_STATUS_OK;
    }
    uint32_t owners = atomic_load_explicit(
        &object->owners, memory_order_acquire
    );
    while (owners != 0U && !atomic_compare_exchange_weak_explicit(
               &object->owners,
               &owners,
               owners - 1U,
               memory_order_acq_rel,
               memory_order_acquire
           )) {
    }
    if (owners == 0U) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    if (owners == 1U) {
        LocalMotionRuntime *runtime = object->runtime;
        if (atomic_load_explicit(
                &object->detached, memory_order_acquire
            ) == 0U) {
            if (localmotion_object_table_remove(
                    &runtime->objects, object
                ) != 0) {
                status = LOCALMOTION_STATUS_INVALID_STATE;
            } else {
                (void)atomic_fetch_sub_explicit(
                    &runtime->registered_objects, 1U, memory_order_acq_rel
                );
            }
        }
        if (status == LOCALMOTION_STATUS_OK) {
            status = release_object_residency(object, 0U, 0U);
        }
    }
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_latch_failure_locked(
            object->runtime,
            status,
            LOCALMOTION_FAILURE_REASON_OBJECT_STATE_REJECTED,
            object->object_id,
            object->allocation_id,
            object->size_bytes
        );
    }
    localmotion_object_release(object);
    return status;
}

LocalMotionStatus localmotion_object_handle_release(
    LocalMotionObjectHandle *handle
) {
    if (handle == NULL) {
        return LOCALMOTION_STATUS_OK;
    }
    const LocalMotionStatus status = localmotion_object_owner_release(
        handle->object
    );
    handle->object = NULL;
    handle->runtime = NULL;
    free(handle);
    return status;
}

LocalMotionStatus localmotion_object_release_generation(
    const LocalMotionObjectHandle *handle,
    uint64_t expected_generation
) {
    if (handle == NULL || handle->runtime == NULL || handle->object == NULL ||
        handle->object->runtime != handle->runtime ||
        atomic_load_explicit(
            &handle->object->detached, memory_order_acquire
        ) != 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    return release_object_residency(
        handle->object, expected_generation, 1U
    );
}
