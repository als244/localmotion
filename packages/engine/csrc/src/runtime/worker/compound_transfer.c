/* A representation conversion uses the selected lane for its physical copy.
 * The I/O join and every collective share one final completion boundary. */
#include "internal.h"
#include "../../common/platform.h"

typedef struct SpillCopy {
    LocalMotionQueuedAction *action;
    uint8_t called;
    uint8_t complete;
} SpillCopy;

static int copy_spill(
    void *context, void *destination, const void *source, uint64_t bytes
) {
    SpillCopy *copy = context;
    LocalMotionQueuedAction *action = copy->action;
    copy->complete = 0U;
    if (copy->called || bytes != action->object->transfer.spill_size_bytes) {
        return -1;
    }
    copy->called = 1U;
    const LocalMotionRouteState *route = action->route;
    if (route->operations->copy(
            route->lane, destination, source, bytes, &action->lane_handle
        ) != 0) return -1;
    if (route->operations->join(route->lane) != 0) return -1;
    if (action->copy_event == NULL) return 0;

    /* The adapter's current stream is the collective stream. Keep the DMA,
       trigger and address-reuse waits on the physical lane. */
    LocalMotionRuntime *runtime = route->lane->runtime;
    if (route->operations->signal(
            route->lane, action->lane_handle, action->copy_event->event
        ) != 0 || runtime->backend.wait_event(
            runtime->backend.state, runtime->fetch_collective_stream,
            action->copy_event->event
        ) != 0) return -1;
    copy->complete = 1U;
    return 0;
}

int localmotion_compound_transfer(
    LocalMotionRuntime *runtime, LocalMotionQueuedAction *action,
    void *destination, const void *source
) {
    const LocalMotionRouteState *route = action->route;
    LocalMotionLane *lane = route->lane;
    if (route->operations->join == NULL) return -1;
    if (localmotion_lane_trace_active(runtime)) {
        action->compound_issued_ns = localmotion_monotonic_ns();
        (void)localmotion_stream_interval_open(
            runtime, &action->compound_interval, lane->stream
        );
    }
    const LocalMotionObjectTransfer *transfer = &action->object->transfer;
    const int pipeline = action->kind == LOCALMOTION_RUNTIME_FETCH &&
        transfer->pipelined_fetch;
    if (pipeline && localmotion_event_lease_create_locked(
            runtime, &action->copy_event
        ) != LOCALMOTION_STATUS_OK) return -1;
    const LocalMotionBackendStream stream = pipeline
        ? runtime->fetch_collective_stream : lane->stream;
    SpillCopy copy = {.action = action};
    const int status = transfer->enqueue(
        transfer->context, lane->backend, stream,
        action->kind == LOCALMOTION_RUNTIME_FETCH, destination, source,
        copy_spill, &copy
    );
    (void)localmotion_stream_interval_close(
        runtime, &action->compound_interval, stream
    );
    return pipeline && !copy.complete ? -1 : status;
}
