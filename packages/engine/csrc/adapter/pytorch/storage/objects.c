#include "internal.h"

#include "../internal.h"

LocalMotionStatus localmotion_pytorch_validate_object_binding(
    uint32_t pool_id,
    uint64_t object_id,
    uint64_t address,
    uint64_t size_bytes
) {
    if (address == 0U && size_bytes != 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    LocalMotionObjectLocationSnapshot snapshot = {0};
    LocalMotionStatus status = localmotion_object_location_snapshot(
        runtime, object_id, pool_id, &snapshot
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    return snapshot.size_bytes == size_bytes && snapshot.has_lease &&
            snapshot.current &&
            snapshot.pointer == (void *)(uintptr_t)address
        ? LOCALMOTION_STATUS_OK
        : LOCALMOTION_STATUS_INVALID_STATE;
}


LocalMotionStatus
localmotion_pytorch_transfer_acquired_object_to_caller(
    uintptr_t acquisition_handle,
    uint32_t object_ordinal,
    uintptr_t consumer_stream,
    uint64_t expected_address,
    uint64_t expected_generation,
    uint64_t expected_allocation_id,
    LocalMotionAllocation *allocation
) {
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    return runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_transfer_acquired_object_to_caller(
              runtime,
              (const LocalMotionObjectAcquisitionHandle *)acquisition_handle,
              object_ordinal,
              localmotion_pytorch_resolve_stream(consumer_stream),
              (const void *)(uintptr_t)expected_address,
              expected_generation,
              expected_allocation_id,
              allocation
          );
}

LocalMotionStatus localmotion_pytorch_release_caller_allocation(
    uint64_t allocation_id,
    uintptr_t stream
) {
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    return runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_memory_pool_free(
              runtime,
              localmotion_pytorch_allocator_pool_id(),
              allocation_id,
              localmotion_pytorch_resolve_stream(stream)
          );
}
