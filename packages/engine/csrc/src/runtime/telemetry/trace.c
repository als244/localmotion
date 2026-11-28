
#include "../internal.h"
#include "../sync/internal.h"
#include "../../common/platform.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local const LocalMotionQueuedAction *trace_action;

void localmotion_trace_action_context(const LocalMotionQueuedAction *action) {
    trace_action = action;
}

int localmotion_trace_context(
    LocalMotionRuntime *runtime, LocalMotionTraceContext *context
) {
    if (context == NULL || !localmotion_lane_trace_active(runtime)) {
        return 0;
    }
    const LocalMotionQueuedAction *action = trace_action;
    *context = (LocalMotionTraceContext){
        .task_id = action != NULL ? action->task_id : localmotion_current_task_id(runtime),
        .object_id = action != NULL ? action->object->object_id : LOCALMOTION_RUNTIME_NO_ID,
        .action_ordinal = action != NULL ? action->action_ordinal : LOCALMOTION_RUNTIME_NO_ID,
        .issued_at_ns = localmotion_lane_origin_instant(runtime, localmotion_monotonic_ns()),
        .source = action == NULL ? 0U : action->kind == LOCALMOTION_RUNTIME_FETCH ? 1U : 2U,
    };
    return 1;
}

int localmotion_trace_event_instant(
    LocalMotionRuntime *runtime, LocalMotionBackendEvent event, uint64_t *instant_ns
) {
    if (instant_ns == NULL || !localmotion_lane_trace_active(runtime) ||
        !runtime->trace_origin_present || event == 0U) {
        return -1;
    }
    int reached = 0;
    if (runtime->backend.query_event(runtime->backend.state, event, &reached) != 0 ||
        !reached) {
        return -1;
    }
    return runtime->backend.elapsed_nanoseconds(
        runtime->backend.state, runtime->trace_origin_event, event, instant_ns
    );
}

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
) {
    if (atomic_load_explicit(&runtime->trace_active, memory_order_acquire) == 0U ||
        atomic_load_explicit(
            &runtime->trace_event_overflow, memory_order_relaxed
        ) != 0U) {
        return;
    }
    uint64_t slot = atomic_load_explicit(
        &runtime->trace_event_count, memory_order_relaxed
    );
    while (slot < runtime->trace_event_capacity &&
           !atomic_compare_exchange_weak_explicit(
               &runtime->trace_event_count,
               &slot,
               slot + 1U,
               memory_order_acq_rel,
               memory_order_relaxed
           )) {
    }
    if (slot >= runtime->trace_event_capacity) {
        atomic_store_explicit(
            &runtime->trace_event_overflow, 1U, memory_order_release
        );
        return;
    }
    const uint64_t timestamp = localmotion_monotonic_ns();
    runtime->trace_events[slot] =
        (LocalMotionTraceEvent){
            .sequence = slot,
            .timestamp_ns = timestamp,
            .step_id = runtime->trace_step_id,
            .task_id = task_id,
            .object_id = object_id,
            .allocation_id = allocation_id,
            .bytes = bytes,
            .detail_0 = detail_0,
            .detail_1 = detail_1,
            .lane_issued_at_ns = lane_issued_at_ns,
            .lane_started_at_ns = lane_started_at_ns,
            .lane_finished_at_ns = lane_finished_at_ns,
            .kind = (uint8_t)kind,
        };
    if (kind == LOCALMOTION_TRACE_SESSION_BEGIN) {
        runtime->trace_began_at_ns = timestamp;
    } else if (kind == LOCALMOTION_TRACE_SESSION_END) {
        runtime->trace_ended_at_ns = timestamp;
    }
}

void localmotion_trace_append_enabled(
    LocalMotionRuntime *runtime,
    LocalMotionTraceEventKind kind,
    uint64_t task_id,
    uint64_t object_id,
    uint64_t allocation_id,
    uint64_t bytes,
    uint64_t detail_0,
    uint64_t detail_1
) {
    localmotion_trace_append_stamped_enabled(
        runtime,
        kind,
        task_id,
        object_id,
        allocation_id,
        bytes,
        detail_0,
        detail_1,
        LOCALMOTION_TRACE_NO_STREAM_TIME,
        LOCALMOTION_TRACE_NO_STREAM_TIME,
        LOCALMOTION_TRACE_NO_STREAM_TIME
    );
}

/* Reserve two events per lane record before tracing. A full timing pool
 * leaves transfers untimed without interrupting execution or growing during
 * the traced step. Caller-owned timing markers reserve their own events. */
static void reserve_timing_events(LocalMotionRuntime *runtime) {
    const uint64_t count =
        2U * LOCALMOTION_MEASURED_TRANSFERS_PER_LANE * (uint64_t)runtime->route_count;
    if (count != 0U) {
        (void)localmotion_event_pool_reserve(
            runtime, &runtime->timing_events, count
        );
    }
}

LocalMotionStatus localmotion_trace_prepare(
    LocalMotionRuntime *runtime,
    const LocalMotionTraceConfig *config
) {
    if (runtime == NULL || config == NULL ||
        config->abi_version != LOCALMOTION_ABI_VERSION ||
        config->event_capacity == 0U ||
        config->allocation_event_capacity == 0U ||
        config->event_capacity > SIZE_MAX / sizeof(LocalMotionTraceEvent) ||
        config->allocation_event_capacity >
            SIZE_MAX / sizeof(LocalMotionAllocationEvent)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    if (status == LOCALMOTION_STATUS_OK &&
        (runtime->trace_active || runtime->allocation_telemetry_active)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    const int grow_events = status == LOCALMOTION_STATUS_OK &&
        runtime->trace_event_capacity < config->event_capacity;
    const int grow_allocations = status == LOCALMOTION_STATUS_OK &&
        runtime->allocation_event_capacity < config->allocation_event_capacity;
    pthread_mutex_unlock(&runtime->mutex);

    LocalMotionTraceEvent *events = grow_events
        ? calloc((size_t)config->event_capacity, sizeof(*events))
        : NULL;
    LocalMotionAllocationEvent *grown_events = grow_allocations
        ? calloc(
            (size_t)config->allocation_event_capacity,
            sizeof(*grown_events)
        )
        : NULL;
    if ((grow_events && events == NULL) ||
        (grow_allocations && grown_events == NULL)) {
        free(events);
        free(grown_events);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }

    pthread_mutex_lock(&runtime->mutex);
    status = localmotion_current_status_locked(runtime);
    if (status == LOCALMOTION_STATUS_OK &&
        (runtime->trace_active || runtime->allocation_telemetry_active)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status == LOCALMOTION_STATUS_OK) {
        if (events != NULL &&
            runtime->trace_event_capacity < config->event_capacity) {
            free(runtime->trace_events);
            runtime->trace_events = events;
            runtime->trace_event_capacity = config->event_capacity;
            events = NULL;
        }
        if (grown_events != NULL &&
            runtime->allocation_event_capacity <
                config->allocation_event_capacity) {
            free(runtime->allocation_events);
            runtime->allocation_events = grown_events;
            runtime->allocation_event_capacity =
                config->allocation_event_capacity;
            grown_events = NULL;
        }
        runtime->trace_allocation_event_capacity =
            config->allocation_event_capacity;
        runtime->trace_prepared = 1;
    }
    pthread_mutex_unlock(&runtime->mutex);
    free(events);
    free(grown_events);
    if (status == LOCALMOTION_STATUS_OK) {
        reserve_timing_events(runtime);
    }
    return status;
}

/* A lane is outside the runtime and cannot read `trace_active` itself. It asks
   so it can record per-transfer detail only while something will read it; the
   counters it keeps regardless. */
int localmotion_lane_trace_active(LocalMotionRuntime *runtime) {
    if (runtime == NULL) {
        return 0;
    }
    return atomic_load_explicit(
               &runtime->trace_active, memory_order_acquire
           ) != 0U
        ? 1 : 0;
}

/* Places a host instant on the origin's axis. A lane whose bytes do not move on
   a stream has only its own clock; this is the one conversion it needs, and the
   runtime owns the anchor because only it knows when the trace began.

   Read without the lock. `trace_origin_present` is written once under the lock
   before `trace_active` is published, and a lane only asks while transferring,
   which is inside a trace it has already seen active. */
uint64_t localmotion_lane_origin_instant(
    LocalMotionRuntime *runtime, uint64_t monotonic_nanoseconds
) {
    if (runtime == NULL || !runtime->trace_origin_present ||
        atomic_load_explicit(&runtime->trace_active, memory_order_acquire) ==
            0U) {
        return LOCALMOTION_LANE_NO_TIME;
    }
    const uint64_t origin = runtime->trace_origin_host_ns;
    if (origin == 0U || monotonic_nanoseconds < origin) {
        /* Before the origin is not a negative instant, it is a transfer this
           trace cannot place -- one issued before the trace began. */
        return LOCALMOTION_LANE_NO_TIME;
    }
    return monotonic_nanoseconds - origin;
}

LocalMotionStatus localmotion_trace_begin(
    LocalMotionRuntime *runtime,
    uint64_t step_id,
    const LocalMotionTimingMarker *origin
) {
    if (runtime == NULL || step_id == LOCALMOTION_RUNTIME_NO_ID) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    if (status == LOCALMOTION_STATUS_OK &&
        (!runtime->trace_prepared || runtime->trace_active ||
         runtime->allocation_telemetry_active)) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (status == LOCALMOTION_STATUS_OK) {
        runtime->trace_event_count = 0U;
        runtime->next_trace_event_sequence = 0U;
        runtime->trace_step_id = step_id;
        runtime->trace_began_at_ns = 0U;
        runtime->trace_ended_at_ns = 0U;
        runtime->trace_event_overflow = 0;
        runtime->allocation_event_count = 0U;
        runtime->next_allocation_event_sequence = 0U;
        runtime->allocation_event_overflow = 0;
        runtime->trace_origin_event = localmotion_timing_marker_event(origin);
        /* The anchor. Tight because the caller records `origin` on an idle
           stream, so the device reaches it at once and this instant is the
           same one -- see the precondition on this call in telemetry.h. */
        runtime->trace_origin_host_ns = localmotion_monotonic_ns();
        runtime->trace_origin_present = origin != NULL;
        runtime->allocation_telemetry_active = 1;
        runtime->trace_active = 1;
        localmotion_append_trace_event_locked(
            runtime,
            LOCALMOTION_TRACE_SESSION_BEGIN,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            0U,
            0U,
            0U
        );
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}

LocalMotionStatus localmotion_trace_end(LocalMotionRuntime *runtime) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    if (!runtime->trace_active) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    } else {
        localmotion_append_trace_event_locked(
            runtime,
            LOCALMOTION_TRACE_SESSION_END,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            0U,
            0U,
            0U
        );
        runtime->trace_active = 0;
        runtime->allocation_telemetry_active = 0;
    }
    pthread_mutex_unlock(&runtime->mutex);
    localmotion_leave_task_scope(runtime);
    return status;
}

LocalMotionStatus localmotion_trace_read(
    LocalMotionRuntime *runtime,
    LocalMotionTraceSummary *summary,
    LocalMotionTraceEvent *events,
    uint64_t event_capacity,
    LocalMotionAllocationEvent *allocation_events,
    uint64_t allocation_event_capacity
) {
    if (runtime == NULL || summary == NULL ||
        (events == NULL && event_capacity != 0U) ||
        (allocation_events == NULL && allocation_event_capacity != 0U)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = LOCALMOTION_STATUS_OK;
    if (runtime->trace_active) {
        status = LOCALMOTION_STATUS_INVALID_STATE;
    } else if ((events != NULL && event_capacity < runtime->trace_event_count) ||
               (allocation_events != NULL &&
                allocation_event_capacity < runtime->allocation_event_count)) {
        status = LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *summary = (LocalMotionTraceSummary){
        .abi_version = LOCALMOTION_ABI_VERSION,
        .step_id = runtime->trace_step_id,
        .event_count = runtime->trace_event_count,
        .allocation_event_count = runtime->allocation_event_count,
        .event_capacity = runtime->trace_event_capacity,
        .allocation_event_capacity = runtime->allocation_event_capacity,
        .began_at_ns = runtime->trace_began_at_ns,
        .ended_at_ns = runtime->trace_ended_at_ns,
        .origin_host_ns =
            runtime->trace_origin_present ? runtime->trace_origin_host_ns : 0U,
        .active = (uint8_t)(runtime->trace_active != 0),
        .event_overflow = (uint8_t)(runtime->trace_event_overflow != 0),
        .allocation_event_overflow =
            (uint8_t)(runtime->allocation_event_overflow != 0),
    };
    if (status == LOCALMOTION_STATUS_OK && events != NULL &&
        runtime->trace_event_count != 0U) {
        memcpy(
            events,
            runtime->trace_events,
            (size_t)runtime->trace_event_count * sizeof(*events)
        );
    }
    if (status == LOCALMOTION_STATUS_OK && allocation_events != NULL &&
        runtime->allocation_event_count != 0U) {
        memcpy(
            allocation_events,
            runtime->allocation_events,
            (size_t)runtime->allocation_event_count * sizeof(*allocation_events)
        );
    }
    pthread_mutex_unlock(&runtime->mutex);
    return status;
}
