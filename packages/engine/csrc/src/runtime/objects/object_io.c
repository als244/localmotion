/* Bounded import/export of idle spill payloads, through whichever way in and
   out a pool's kind provides; a device pool without them refuses. */
#include "../internal.h"

#include <stdint.h>
#include <string.h>

/* Where a lease sits in its pool.
   Both directions across the pool's edge need this and neither may use the
   lease pointer instead: for a kind whose region lives on another machine the
   pointer is meaningful only to that kind, while the offset is meaningful to
   everyone. */
static uint64_t lease_offset(
    const LocalMotionMemoryPool *pool,
    const LocalMotionObjectLocation *location
) {
    return (uint64_t)(
        (const char *)location->lease->pointer - (const char *)pool->base
    );
}

/* A kind that provides no way in or out is one whose region this process
   addresses itself, with one exception: the built-in device kind leaves both
   entries NULL although its region is device memory, where an ordinary copy
   would fault at the first byte. Object I/O there is refused, not tried. */
static int pool_refuses_object_io(const LocalMotionMemoryPool *pool) {
    return pool->kind == LOCALMOTION_POOL_DEVICE &&
        (pool->memory.read == NULL || pool->memory.write == NULL);
}

static LocalMotionStatus write_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    const void *source,
    uint64_t bytes,
    uint64_t offset,
    int exact
) {
    if (localmotion_runtime_pool(runtime, pool_id) == NULL || bytes > SIZE_MAX ||
        (bytes != 0U && source == NULL)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (pool_refuses_object_io(localmotion_runtime_pool(runtime, pool_id))) {
        return LOCALMOTION_STATUS_UNSUPPORTED;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    LocalMotionObject *object = localmotion_find_object(runtime, object_id);
    if (status != LOCALMOTION_STATUS_OK) {
        goto done;
    }
    const uint64_t size = object == NULL ? 0U : localmotion_object_pool_bytes(
        object, localmotion_runtime_pool(runtime, pool_id)
    );
    if (object == NULL || offset > size || bytes > size - offset ||
        (exact && bytes != size) ||
        localmotion_object_location(object, pool_id)->lease == NULL ||
        object->residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
        object->allocation_id != LOCALMOTION_RUNTIME_NO_ID) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto done;
    }
    if (bytes != 0U) {
        LocalMotionObjectLocation *location = localmotion_object_location(
            object, pool_id
        );
        LocalMotionMemoryPool *const pool =
            localmotion_runtime_pool(runtime, pool_id);
        if (pool->memory.write != NULL) {
            /* A kind whose region this process cannot address writes it
               itself; everyone else is an ordinary copy. */
            if (pool->memory.write(
                    pool->memory_state,
                    lease_offset(pool, location) + offset,
                    source,
                    bytes
                ) != 0) {
                status = LOCALMOTION_STATUS_BACKEND_FAILURE;
                goto done;
            }
        } else {
            memcpy((char *)location->lease->pointer + offset, source, (size_t)bytes);
        }
    }
    LocalMotionObjectLocation *location = localmotion_object_location(
        object, pool_id
    );
    location->current = 1U;
    location->version = object->authoritative_version;

done:
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

static LocalMotionStatus read_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    void *destination,
    uint64_t bytes,
    uint64_t offset,
    int exact
) {
    if (localmotion_runtime_pool(runtime, pool_id) == NULL || bytes > SIZE_MAX ||
        (bytes != 0U && destination == NULL)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (pool_refuses_object_io(localmotion_runtime_pool(runtime, pool_id))) {
        return LOCALMOTION_STATUS_UNSUPPORTED;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    LocalMotionObject *object = localmotion_find_object(runtime, object_id);
    LocalMotionObjectLocation *location = object == NULL
        ? NULL : localmotion_object_location(object, pool_id);
    if (status != LOCALMOTION_STATUS_OK) {
        goto read_done;
    }
    /* The requirement is that the copy being read is the authoritative one: it
       exists, it is current, and its version is the object's. Whether a copy
       also lives somewhere else does not bear on that. Requiring sole residency
       as well conflated "this copy is authoritative" with "this is the only
       copy", so a caller could not read state that was also on the device --
       which a checkpoint has to be able to do without first giving up residency
       to get at it. */
    const uint64_t size = object == NULL ? 0U : localmotion_object_pool_bytes(
        object, localmotion_runtime_pool(runtime, pool_id)
    );
    if (object == NULL || offset > size || bytes > size - offset ||
        (exact && bytes != size) ||
        location->lease == NULL || !location->current ||
        location->version != object->authoritative_version) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
        goto read_done;
    }
    if (bytes != 0U) {
        LocalMotionMemoryPool *const pool =
            localmotion_runtime_pool(runtime, pool_id);
        if (pool->memory.read != NULL) {
            if (pool->memory.read(
                    pool->memory_state,
                    lease_offset(pool, location) + offset,
                    destination,
                    bytes
                ) != 0) {
                status = LOCALMOTION_STATUS_BACKEND_FAILURE;
                goto read_done;
            }
        } else {
            memcpy(destination, (const char *)location->lease->pointer + offset,
                   (size_t)bytes);
        }
    }

read_done:
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

LocalMotionStatus localmotion_write_object(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    const void *source, uint64_t bytes
) {
    return write_object(runtime, object_id, pool_id, source, bytes, 0U, 1);
}

LocalMotionStatus localmotion_read_object(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    void *destination, uint64_t bytes
) {
    return read_object(runtime, object_id, pool_id, destination, bytes, 0U, 1);
}

LocalMotionStatus localmotion_write_object_range(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    const void *source, uint64_t offset, uint64_t bytes
) {
    return write_object(runtime, object_id, pool_id, source, bytes, offset, 0);
}

LocalMotionStatus localmotion_read_object_range(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    void *destination, uint64_t offset, uint64_t bytes
) {
    return read_object(runtime, object_id, pool_id, destination, bytes, offset, 0);
}
