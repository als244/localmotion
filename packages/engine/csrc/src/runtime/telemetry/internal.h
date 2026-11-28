#ifndef LOCALMOTION_RUNTIME_TELEMETRY_INTERNAL_H
#define LOCALMOTION_RUNTIME_TELEMETRY_INTERNAL_H

/*
 * The allocation-event ring, the trace ring, and the backend profiler.
 *
 * All three are diagnostic records. A step never depends on one: a full ring
 * stops recording, and a missing profiler callback is a no-op.
 */

#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

#include "../memory/internal.h"

void localmotion_append_allocation_event_locked(
    LocalMotionRuntime *runtime,
    const LocalMotionMemoryLease *allocation,
    LocalMotionAllocationEventKind kind,
    LocalMotionAllocationCategory category
);

void localmotion_trace_append_stamped_enabled(
    LocalMotionRuntime *runtime,
    LocalMotionTraceEventKind kind,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t bytes,
    uint64_t detail_0,
    uint64_t detail_1,
    uint64_t lane_issued_at_ns,
    uint64_t lane_started_at_ns,
    uint64_t lane_finished_at_ns
);
void localmotion_trace_append_enabled(
    LocalMotionRuntime *runtime,
    LocalMotionTraceEventKind kind,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t bytes,
    uint64_t detail_0,
    uint64_t detail_1
);



void localmotion_profiler_name_current_thread(
    const LocalMotionBackend *backend, const char *name
);

void localmotion_profiler_name_stream(
    const LocalMotionBackend *backend,
    LocalMotionBackendStream stream,
    const char *name
);


#endif
