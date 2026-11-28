/* Timing work on the device, against the runtime's own events. */

#include <stdlib.h>

#include "../internal.h"
#include "internal.h"

#include <localmotion/runtime/timing.h>

struct LocalMotionTimingMarker {
    LocalMotionRuntime *runtime;
    LocalMotionEventLease *lease;
};

LocalMotionStatus localmotion_timing_marker_create(
    LocalMotionRuntime *runtime,
    LocalMotionTimingMarker **marker
) {
    if (runtime == NULL || marker == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *marker = NULL;
    LocalMotionTimingMarker *record = calloc(1U, sizeof(*record));
    if (record == NULL) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    LocalMotionStatus status = localmotion_event_lease_acquire(
        runtime, &runtime->timing_events, &record->lease
    );
    if (status != LOCALMOTION_STATUS_OK) {
        /* The pool is sealed with nothing free: its reserve belongs to the
         * lanes a trace measures, and a marker must not eat it. Taking a
         * marker is cold -- a caller takes them before it times anything --
         * so grow the pool for this one, which is the further reservation
         * that may raise driver creates after sealing. */
        status = localmotion_event_pool_reserve(
            runtime, &runtime->timing_events, 1U
        );
        if (status == LOCALMOTION_STATUS_OK) {
            status = localmotion_event_lease_acquire(
                runtime, &runtime->timing_events, &record->lease
            );
        }
    }
    if (status != LOCALMOTION_STATUS_OK) {
        free(record);
        return status;
    }
    record->runtime = runtime;
    *marker = record;
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_timing_marker_record(
    LocalMotionTimingMarker *marker,
    uint64_t compute_stream
) {
    if (marker == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionBackend *backend = &marker->runtime->backend;
    LocalMotionBackendStream stream =
        backend->resolve_stream(backend->state, compute_stream);
    if (backend->record_event(backend->state, marker->lease->event, stream) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionBackendEvent localmotion_timing_marker_event(
    const LocalMotionTimingMarker *marker
) {
    if (marker == NULL) {
        return (LocalMotionBackendEvent){0};
    }
    return marker->lease->event;
}

LocalMotionStatus localmotion_timing_marker_query(
    const LocalMotionTimingMarker *marker,
    uint8_t *reached
) {
    if (marker == NULL || reached == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionBackend *backend = &marker->runtime->backend;
    int complete = 0;
    if (backend->query_event(backend->state, marker->lease->event, &complete) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    *reached = complete != 0 ? 1U : 0U;
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_timing_marker_wait(
    const LocalMotionTimingMarker *marker
) {
    if (marker == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionBackend *backend = &marker->runtime->backend;
    if (backend->synchronize_event(backend->state, marker->lease->event) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_timing_elapsed(
    const LocalMotionTimingMarker *from,
    const LocalMotionTimingMarker *to,
    uint8_t *reached,
    uint64_t *nanoseconds
) {
    if (from == NULL || to == NULL || reached == NULL || nanoseconds == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *reached = 0U;
    LocalMotionBackend *backend = &from->runtime->backend;
    int complete = 0;
    if (backend->query_event(backend->state, to->lease->event, &complete) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    if (complete == 0) {
        /* The device has not reached the later marker yet. */
        return LOCALMOTION_STATUS_OK;
    }
    uint64_t elapsed = 0U;
    if (backend->elapsed_nanoseconds(
            backend->state, from->lease->event, to->lease->event, &elapsed
        ) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    *nanoseconds = elapsed;
    *reached = 1U;
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_timing_stream_wait(
    LocalMotionRuntime *runtime,
    uint64_t compute_stream
) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionBackend *backend = &runtime->backend;
    LocalMotionBackendStream stream =
        backend->resolve_stream(backend->state, compute_stream);
    if (backend->synchronize_stream(backend->state, stream) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return LOCALMOTION_STATUS_OK;
}

void localmotion_timing_marker_release(LocalMotionTimingMarker *marker) {
    if (marker == NULL) {
        return;
    }
    (void)localmotion_event_lease_release(marker->runtime, marker->lease);
    free(marker);
}
