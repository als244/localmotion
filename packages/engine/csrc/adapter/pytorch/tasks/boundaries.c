#include "internal.h"

#include "../internal.h"

#include <stdatomic.h>
#include <stdio.h>

/* The profiler range name of a task: its label, or its id when it has none. */
static void format_task_range_name(
    char *destination,
    size_t destination_bytes,
    const char *operation,
    const LocalMotionTaskHandle *handle
) {
    const uint64_t task_id = localmotion_task_id(handle);
    const char *label = localmotion_task_trace_label(handle);
    if (label != NULL && label[0] != '\0') {
        (void)snprintf(
            destination,
            destination_bytes,
            "localmotion.pytorch.%s.%s",
            operation,
            label
        );
    } else {
        (void)snprintf(
            destination,
            destination_bytes,
            "localmotion.pytorch.%s.canonical_%llu",
            operation,
            (unsigned long long)task_id
        );
    }
}


LocalMotionStatus localmotion_pytorch_before_task_handle(
    uintptr_t task_handle,
    uintptr_t compute_stream_address,
    const LocalMotionObjectBinding **bindings,
    uint32_t *binding_count
) {
    const LocalMotionTaskHandle *handle =
        (const LocalMotionTaskHandle *)task_handle;
    const uint64_t task_id = localmotion_task_id(handle);
    if (localmotion_pytorch_task_range_active() || task_handle == 0U ||
        task_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    /* Naming the range costs a format; skip it when nothing would show. */
    char range_name[384];
    const char *name = NULL;
    if (localmotion_profiler_annotations_enabled(localmotion_pytorch_runtime())
        != 0U) {
        format_task_range_name(range_name, sizeof(range_name), "task", handle);
        name = range_name;
    }
    localmotion_pytorch_task_range_begin(
        name, localmotion_task_trace_label(handle)
    );
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    LocalMotionStatus status = runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_before_task_handle(
            runtime,
            handle,
            localmotion_pytorch_resolve_stream(compute_stream_address),
            bindings,
            binding_count
        );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_task_range_end();
    }
    return status;
}

LocalMotionStatus localmotion_pytorch_wait_task_allocations(
    uintptr_t task_handle,
    uintptr_t compute_stream_address
) {
    const LocalMotionTaskHandle *handle =
        (const LocalMotionTaskHandle *)task_handle;
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    return runtime == NULL || task_handle == 0U
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_wait_task_allocations_handle(
            runtime,
            handle,
            localmotion_pytorch_resolve_stream(compute_stream_address)
        );
}

LocalMotionStatus localmotion_pytorch_after_task_handle(
    uintptr_t task_handle,
    uintptr_t compute_stream_address
) {
    const LocalMotionTaskHandle *handle =
        (const LocalMotionTaskHandle *)task_handle;
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    LocalMotionStatus status =
        runtime == NULL || task_handle == 0U
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_after_task_handle(
            runtime,
            handle,
            localmotion_pytorch_resolve_stream(compute_stream_address)
        );
    localmotion_pytorch_task_range_end();
    return status;
}

LocalMotionStatus localmotion_pytorch_abort_task_handle(
    uintptr_t task_handle
) {
    const LocalMotionTaskHandle *handle =
        (const LocalMotionTaskHandle *)task_handle;
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    const LocalMotionStatus status = runtime == NULL
        ? LOCALMOTION_STATUS_CLOSED
        : localmotion_abort_task_handle(
              runtime, handle
          );
    localmotion_pytorch_task_range_end();
    return status;
}
