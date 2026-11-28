#include "internal.h"

#include "../internal.h"
#include "../failure/internal.h"

#include <pthread.h>
#include <stdatomic.h>

static LocalMotionRuntime *acquire_allocator_callback_runtime(
    int32_t *device_ordinal
) {
    if (atomic_load_explicit(
            &adapter.shutdown_started, memory_order_acquire
        ) != 0U) {
        *device_ordinal = localmotion_pytorch_device_ordinal();
        return NULL;
    }
    (void)atomic_fetch_add_explicit(
        &adapter.active_allocator_callbacks, 1U, memory_order_acq_rel
    );
    if (atomic_load_explicit(
            &adapter.shutdown_started, memory_order_acquire
        ) != 0U) {
        (void)atomic_fetch_sub_explicit(
            &adapter.active_allocator_callbacks, 1U, memory_order_release
        );
        *device_ordinal = localmotion_pytorch_device_ordinal();
        return NULL;
    }
    *device_ordinal = localmotion_pytorch_device_ordinal();
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    if (runtime == NULL) {
        (void)atomic_fetch_sub_explicit(
            &adapter.active_allocator_callbacks, 1U, memory_order_release
        );
    }
    return runtime;
}

static void release_allocator_callback_runtime(void) {
    (void)atomic_fetch_sub_explicit(
        &adapter.active_allocator_callbacks, 1U, memory_order_release
    );
}

LocalMotionStatus localmotion_pytorch_allocation_for_pointer(
    uint64_t address,
    LocalMotionAllocation *allocation
) {
    if (address == 0U || allocation == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    return runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_memory_pool_allocation_for_pointer(
              runtime,
              localmotion_pytorch_allocator_pool_id(),
              (const void *)(uintptr_t)address,
              allocation
          );
}

void *localmotion_pytorch_backend_malloc_impl(
    ptrdiff_t bytes,
    int32_t device_ordinal,
    void *stream
) {
    const LocalMotionProfilerRange range =
        localmotion_profiler_range_begin(localmotion_pytorch_runtime(), "localmotion.runtime.allocate");
    pthread_mutex_lock(&adapter.mutex);
    ++adapter.allocation_callbacks;
    if (bytes == 0) {
        ++adapter.zero_size_allocation_callbacks;
    }
    pthread_mutex_unlock(&adapter.mutex);
    int32_t expected_device;
    LocalMotionRuntime *runtime = acquire_allocator_callback_runtime(
        &expected_device
    );
    if (bytes == 0 && runtime == NULL) {
        localmotion_profiler_range_end(localmotion_pytorch_runtime(), range);
        return NULL;
    }
    if (bytes == 0 && runtime != NULL && device_ordinal == expected_device) {
        localmotion_profiler_range_end(localmotion_pytorch_runtime(), range);
        release_allocator_callback_runtime();
        return NULL;
    }
    if (runtime == NULL || bytes < 0 || device_ordinal != expected_device) {
        localmotion_pytorch_latch_failure(
            runtime == NULL ? LOCALMOTION_STATUS_CLOSED
                            : LOCALMOTION_STATUS_INVALID_ARGUMENT,
            device_ordinal,
            NULL,
            bytes < 0 ? 0U : (uint64_t)bytes
        );
        localmotion_profiler_range_end(localmotion_pytorch_runtime(), range);
        if (runtime != NULL) {
            release_allocator_callback_runtime();
        }
        return NULL;
    }
    LocalMotionAllocation allocation = {0};
    LocalMotionStatus status = localmotion_memory_pool_allocate(
        runtime,
        localmotion_pytorch_allocator_pool_id(),
        (uint64_t)bytes,
        256U,
        localmotion_pytorch_resolve_stream((uintptr_t)stream),
        &allocation
    );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_latch_failure(status, device_ordinal, NULL, (uint64_t)bytes);
        localmotion_profiler_range_end(localmotion_pytorch_runtime(), range);
        release_allocator_callback_runtime();
        return NULL;
    }
    localmotion_profiler_range_end(localmotion_pytorch_runtime(), range);
    release_allocator_callback_runtime();
    return allocation.pointer;
}

void localmotion_pytorch_backend_free(
    void *address,
    size_t bytes,
    int32_t device_ordinal,
    void *stream
) {
    pthread_mutex_lock(&adapter.mutex);
    ++adapter.free_callbacks;
    pthread_mutex_unlock(&adapter.mutex);
    if (address == NULL) {
        return;
    }
    int32_t expected_device;
    LocalMotionRuntime *runtime = acquire_allocator_callback_runtime(
        &expected_device
    );
    if (runtime == NULL) {
        return;
    }
    if (device_ordinal != expected_device) {
        localmotion_pytorch_latch_failure(
            LOCALMOTION_STATUS_INVALID_ARGUMENT,
            device_ordinal,
            address,
            (uint64_t)bytes
        );
        release_allocator_callback_runtime();
        return;
    }
    LocalMotionAllocation allocation = {0};
    LocalMotionStatus status =
        localmotion_memory_pool_allocation_for_pointer(
            runtime, localmotion_pytorch_allocator_pool_id(), address, &allocation
    );
    if (status != LOCALMOTION_STATUS_OK) {
        pthread_mutex_lock(&adapter.mutex);
        ++adapter.pointer_lookup_failures;
        pthread_mutex_unlock(&adapter.mutex);
        localmotion_pytorch_latch_failure(status, device_ordinal, address, (uint64_t)bytes);
        release_allocator_callback_runtime();
        return;
    }
    status = localmotion_memory_pool_free(
        runtime,
        localmotion_pytorch_allocator_pool_id(),
        allocation.allocation_id,
        localmotion_pytorch_resolve_stream((uintptr_t)stream)
    );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_latch_failure(status, device_ordinal, address, (uint64_t)bytes);
    }
    release_allocator_callback_runtime();
}

void localmotion_pytorch_backend_record_stream(void *address, void *stream) {
    pthread_mutex_lock(&adapter.mutex);
    ++adapter.record_stream_callbacks;
    pthread_mutex_unlock(&adapter.mutex);
    if (address == NULL) {
        return;
    }
    int32_t device_ordinal;
    LocalMotionRuntime *runtime = acquire_allocator_callback_runtime(
        &device_ordinal
    );
    if (runtime == NULL) {
        return;
    }
    LocalMotionAllocation allocation = {0};
    LocalMotionStatus status =
        localmotion_memory_pool_allocation_for_pointer(
            runtime, localmotion_pytorch_allocator_pool_id(), address, &allocation
    );
    if (status != LOCALMOTION_STATUS_OK) {
        pthread_mutex_lock(&adapter.mutex);
        ++adapter.pointer_lookup_failures;
        pthread_mutex_unlock(&adapter.mutex);
        localmotion_pytorch_latch_failure(status, device_ordinal, address, 0U);
        release_allocator_callback_runtime();
        return;
    }
    status = localmotion_memory_pool_record_stream(
        runtime,
        localmotion_pytorch_allocator_pool_id(),
        allocation.allocation_id,
        localmotion_pytorch_resolve_stream((uintptr_t)stream)
    );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_latch_failure(status, device_ordinal, address, 0U);
    }
    release_allocator_callback_runtime();
}
