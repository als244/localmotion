#include "internal.h"

#include "../internal.h"

#include <stdio.h>

LocalMotionStatus localmotion_pytorch_allocation_scope_begin(
    uint64_t plan_id,
    uint64_t scope_id
) {
    if (localmotion_pytorch_task_range_active()) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    const uint64_t measurement_base = LOCALMOTION_PYTORCH_MEASUREMENT_SCOPE_BASE;
    char range_name[192];
    (void)snprintf(
        range_name,
        sizeof(range_name),
        "localmotion.pytorch.measurement.allocation_scope_%06llu",
        (unsigned long long)(
            scope_id >= measurement_base ? scope_id - measurement_base : scope_id
        )
    );
    localmotion_pytorch_task_range_begin(range_name, NULL);
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    const LocalMotionStatus status = runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_allocation_scope_begin(
              runtime,
              localmotion_pytorch_allocator_pool_id(),
              plan_id,
              scope_id
          );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_task_range_end();
    }
    return status;
}

LocalMotionStatus localmotion_pytorch_allocation_scope_end(
    uint64_t scope_id,
    uintptr_t compute_stream_address
) {
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    const LocalMotionStatus status = runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_allocation_scope_end(
              runtime,
              scope_id,
              localmotion_pytorch_resolve_stream(compute_stream_address)
          );
    localmotion_pytorch_task_range_end();
    return status;
}

void localmotion_pytorch_allocation_scope_abort(void) {
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    localmotion_allocation_scope_abort(runtime);
    localmotion_pytorch_task_range_end();
}
