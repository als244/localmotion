/* The object table: finding, registering and renaming an entry. */
#include "../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

LocalMotionObject *localmotion_find_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id
) {
    return localmotion_object_table_find(&runtime->objects, object_id);
}

LocalMotionStatus localmotion_register_object(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectDescription *description
) {
    if (runtime == NULL || description == NULL ||
        description->object_id == LOCALMOTION_RUNTIME_NO_ID ||
        description->retain_spill_copy > 1U ||
        description->initially_resident > 1U ||
        (description->transfer != NULL &&
         (description->transfer->retain == NULL || description->transfer->release == NULL ||
          description->transfer->enqueue == NULL ||
          description->transfer->pipelined_fetch > 1U ||
          (description->transfer->pipelined_fetch &&
           !(description->transfer->collective_directions & 1U))))) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if (localmotion_find_object(runtime, description->object_id) != NULL) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (description->transfer != NULL && description->transfer->pipelined_fetch &&
        !runtime->fetch_collective_stream_created) {
        if (runtime->backend.create_stream(
                runtime->backend.state, &runtime->fetch_collective_stream
            ) != 0) {
            status = LOCALMOTION_STATUS_BACKEND_FAILURE;
            goto done;
        }
        runtime->fetch_collective_stream_created = 1U;
        localmotion_profiler_name_stream(
            &runtime->backend, runtime->fetch_collective_stream, "fetch_collectives"
        );
    }
    LocalMotionObject *created = calloc(1U, sizeof(*created));
    if (created == NULL) {
        status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        goto done;
    }
    created->locations = calloc(
        runtime->pool_count, sizeof(*created->locations)
    );
    if (created->locations == NULL) {
        free(created);
        status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        goto done;
    }
    created->location_count = runtime->pool_count;
    created->runtime = runtime;
    atomic_init(&created->references, 1U);
    atomic_init(&created->owners, 1U);
    atomic_init(&created->registration_owned, 1U);
    atomic_init(&created->detached, 0U);
    atomic_init(&created->unpublished_fetch_count, 0U);
    if (pthread_mutex_init(&created->lock, NULL) != 0) {
        free(created->locations);
        free(created);
        status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        goto done;
    }
    created->object_id = description->object_id;
    created->size_bytes = description->size_bytes;
    created->has_transfer = description->transfer != NULL;
    if (created->has_transfer) {
        created->transfer = *description->transfer;
    }
    created->authoritative_version = description->initial_version;
    created->retain_spill_copy = description->retain_spill_copy;
    created->allocation_id = LOCALMOTION_RUNTIME_NO_ID;
    created->residency = description->initially_resident
        ? LOCALMOTION_OBJECT_SPILL_ONLY
        : LOCALMOTION_OBJECT_RELEASED;
    LocalMotionMemoryPool *initial_pool = description->initially_resident
        ? localmotion_runtime_pool(runtime, description->initial_pool_id)
        : NULL;
    if (description->initially_resident && initial_pool == NULL) {
        pthread_mutex_destroy(&created->lock);
        free(created->locations);
        free(created);
        status = LOCALMOTION_STATUS_INVALID_ARGUMENT;
        goto done;
    }
    if (initial_pool != NULL) {
        localmotion_memory_pool_lock_foreground(initial_pool);
        LocalMotionMemoryLease *initial_lease =
            localmotion_memory_pool_acquire_lease_record_locked(
                runtime,
                initial_pool,
                LOCALMOTION_ALLOCATION_ORIGIN_RUNTIME_OBJECT
            );
        int reserve_status = -1;
        if (initial_lease != NULL) {
            reserve_status = localmotion_memory_pool_reserve_lease_locked(
                initial_pool,
                initial_lease,
                localmotion_object_pool_bytes(created, initial_pool),
                1U,
                LOCALMOTION_MEMORY_FIRST_FIT
            );
        }
        if (reserve_status != 0 && initial_lease != NULL) {
            localmotion_memory_pool_try_recycle_lease_record_locked(
                initial_lease
            );
        }
        localmotion_memory_pool_unlock_foreground(initial_pool);
        if (reserve_status != 0) {
            pthread_mutex_destroy(&created->lock);
            free(created->locations);
            free(created);
            status = LOCALMOTION_STATUS_OUT_OF_MEMORY;
            goto done;
        }
        LocalMotionObjectLocation *initial = localmotion_object_location(
            created, description->initial_pool_id
        );
        initial->lease = initial_lease;
        initial->owns_lease = 1U;
        initial->lease->state = LOCALMOTION_LEASE_IN_USE;
        initial->current = 1U;
        initial->version = description->initial_version;
    }
    if (localmotion_object_table_insert(&runtime->objects, created) != 0) {
        LocalMotionObjectLocation *initial = initial_pool == NULL
            ? NULL : localmotion_object_location(
                created, description->initial_pool_id
            );
        if (initial != NULL && initial->lease != NULL) {
            localmotion_memory_pool_lock_foreground(initial_pool);
            (void)localmotion_memory_pool_release_lease_locked(
                initial->lease
            );
            localmotion_memory_pool_try_recycle_lease_record_locked(
                initial->lease
            );
            localmotion_memory_pool_unlock_foreground(initial_pool);
            initial->lease = NULL;
            initial->owns_lease = 0U;
        }
        pthread_mutex_destroy(&created->lock);
        free(created->locations);
        free(created);
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (created->has_transfer) {
        created->transfer.retain(created->transfer.context);
    }
    ++runtime->registered_objects;

done:
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

LocalMotionStatus localmotion_bind_spill_view(
    LocalMotionRuntime *runtime,
    uint64_t view_id,
    uint64_t source_id,
    uint32_t pool_id
) {
    if (runtime == NULL || view_id == source_id) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        pthread_mutex_unlock(&runtime->mutex);
        return status;
    }
    LocalMotionMemoryPool *pool = localmotion_runtime_pool(runtime, pool_id);
    LocalMotionObject *source = localmotion_object_table_acquire(
        &runtime->objects, source_id
    );
    LocalMotionObject *view = localmotion_object_table_acquire(
        &runtime->objects, view_id
    );
    status = LOCALMOTION_STATUS_INVALID_STATE;
    if (pool == NULL || pool->kind == LOCALMOTION_POOL_DEVICE ||
        source == NULL || view == NULL || !source->has_transfer ||
        view->has_transfer || !source->retain_spill_copy ||
        !view->retain_spill_copy || view->size_bytes == 0U ||
        view->size_bytes != localmotion_object_spill_bytes(source)) {
        goto done;
    }
    pthread_mutex_lock(&source->lock);
    pthread_mutex_lock(&view->lock);
    LocalMotionObjectLocation *stored = localmotion_object_location(source, pool_id);
    LocalMotionObjectLocation *local = localmotion_object_location(view, pool_id);
    if (source->residency == LOCALMOTION_OBJECT_SPILL_ONLY &&
        view->residency == LOCALMOTION_OBJECT_RELEASED && view->generation == 0U &&
        source->action_head == NULL && view->action_head == NULL &&
        stored != NULL && stored->current && stored->owns_lease &&
        stored->lease != NULL && stored->lease->pool == pool &&
        local != NULL && local->lease == NULL) {
        localmotion_memory_pool_lock_foreground(pool);
        if (stored->lease->extra_spill_owners != UINT32_MAX) {
            ++stored->lease->extra_spill_owners;
            *local = *stored;
            view->authoritative_version = stored->version;
            view->residency = LOCALMOTION_OBJECT_SPILL_ONLY;
            status = LOCALMOTION_STATUS_OK;
        }
        localmotion_memory_pool_unlock_foreground(pool);
    }
    pthread_mutex_unlock(&view->lock);
    pthread_mutex_unlock(&source->lock);
done:
    pthread_mutex_unlock(&runtime->mutex);
    localmotion_object_release(view);
    localmotion_object_release(source);
    return status;
}

LocalMotionStatus localmotion_unregister_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id
) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    LocalMotionObject *object = localmotion_object_table_acquire(
        &runtime->objects, object_id
    );
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if (object == NULL) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    pthread_mutex_lock(&runtime->actions.lock);
    for (LocalMotionQueuedAction *action = runtime->actions.head;
         action != NULL; action = action->next) {
        if (action->object == object) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            pthread_mutex_unlock(&runtime->actions.lock);
            goto done;
        }
    }
    pthread_mutex_unlock(&runtime->actions.lock);
    uint8_t expected_registration = 1U;
    if (!atomic_compare_exchange_strong_explicit(
            &object->registration_owned,
            &expected_registration,
            0U,
            memory_order_acq_rel,
            memory_order_acquire
        )) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }

done:
    pthread_mutex_unlock(&runtime->mutex);
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_object_owner_release(object);
    }
    localmotion_object_release(object);
    return status;
}

LocalMotionStatus localmotion_rekey_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint64_t replacement_object_id
) {
    if (runtime == NULL || object_id == LOCALMOTION_RUNTIME_NO_ID ||
        replacement_object_id == LOCALMOTION_RUNTIME_NO_ID ||
        object_id == replacement_object_id) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    LocalMotionObject *object = localmotion_find_object(runtime, object_id);
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if (object == NULL ||
        localmotion_find_object(runtime, replacement_object_id) != NULL ||
        object->allocation_id != LOCALMOTION_RUNTIME_NO_ID ||
        object->has_readiness_event ||
        (object->residency != LOCALMOTION_OBJECT_SPILL_ONLY &&
         object->residency != LOCALMOTION_OBJECT_RELEASED)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    pthread_mutex_lock(&runtime->actions.lock);
    for (LocalMotionQueuedAction *action = runtime->actions.head;
         action != NULL; action = action->next) {
        if (action->object == object) {
            status = LOCALMOTION_STATUS_INVALID_STATE;
            break;
        }
    }
    pthread_mutex_unlock(&runtime->actions.lock);
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    if (localmotion_object_table_rekey(
            &runtime->objects, object, replacement_object_id
        ) != 0) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }

done:
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}
