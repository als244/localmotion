/* The lane between a pinned-host pool and a device pool, either direction. */
#include "../internal.h"
#include "../../common/platform.h"

#include <stdlib.h>

/*
 * A thin table over the backend: a wait is `wait_event` on this lane's
 * stream, a copy is whichever backend copy entry the direction calls for, and
 * a signal is `record_event`.
 *
 * One instance per route. Direction is not configured: it is `from_kind` and
 * `to_kind` in the common struct, which the runtime fills from the description
 * this lane was found through. A route has one direction for its whole life,
 * and only one place says which.
 */

/* A timing record stays occupied until the runtime queries the completed
 * transfer. A full ring leaves new transfers untimed; it never overwrites an
 * outstanding record or reuses that transfer's timing events. */
typedef struct MeasuredTransfer {
    uint64_t handle;
    uint64_t bytes;
    /* When the runtime handed this transfer over, on the host clock. The
       interval below is on the device's, so this is the one instant the lane
       reads a clock for -- a third timing event on the stream would cost the
       copy path something per transfer, and this costs it a read. */
    uint64_t issued_host_ns;
    LocalMotionStreamInterval interval;
} MeasuredTransfer;

typedef struct PinnedHostDeviceLane {
    LocalMotionLane base;

    /*
     * Handles are numbered from 1 over the lane's life, and 1 is the first
     * because 0 is how `copy` says it kept nothing. The counter is atomic
     * because calibration calls a lane off the worker thread; it costs one
     * relaxed add, and only on the traced path.
     */
    _Atomic uint64_t next_handle;
    MeasuredTransfer measured[LOCALMOTION_MEASURED_TRANSFERS_PER_LANE];
} PinnedHostDeviceLane;

static MeasuredTransfer *slot_of(PinnedHostDeviceLane *self, uint64_t handle) {
    return &self->measured[(handle - 1U) % LOCALMOTION_MEASURED_TRANSFERS_PER_LANE];
}

static int pinned_host_device_create(
    const LocalMotionLane *base, void *configuration, LocalMotionLane **lane
) {
    (void)configuration;
    if (base == NULL || lane == NULL) {
        return -1;
    }
    PinnedHostDeviceLane *created = calloc(1U, sizeof(*created));
    if (created == NULL) {
        return -1;
    }
    created->base = *base;
    atomic_store_explicit(&created->next_handle, 1U, memory_order_relaxed);
    *lane = &created->base;
    return 0;
}

static int pinned_host_device_wait(LocalMotionLane *lane, LocalMotionBackendEvent event) {
    localmotion_lane_counted(&lane->waits, 1U);
    /* A device-side wait always enqueues, so this never asks for a retry. */
    return lane->backend->wait_event(lane->backend->state, lane->stream, event) == 0
        ? 0
        : -1;
}

static int pinned_host_device_copy(
    LocalMotionLane *lane,
    void *destination,
    const void *source,
    uint64_t bytes,
    uint64_t *handle
) {
    PinnedHostDeviceLane *self = (PinnedHostDeviceLane *)lane;
    const LocalMotionBackend *backend = lane->backend;
    *handle = 0U;

    /*
     * A traced transfer is bracketed on this lane's stream: the interval opens
     * just before the copy and closes just after it, ahead of whatever event
     * `signal` records, so observing the completion guarantees the interval is
     * readable. An untraced transfer pays the one question and nothing else,
     * and an interval that cannot be opened is a gap in the trace rather than
     * a failed transfer -- so nothing below branches on it.
     */
    MeasuredTransfer *record = NULL;
    if (localmotion_lane_trace_active(lane->runtime)) {
        const uint64_t claimed = atomic_fetch_add_explicit(
            &self->next_handle, 1U, memory_order_relaxed
        );
        record = slot_of(self, claimed);
        if (record->handle != 0U) {
            record = NULL;
        } else {
            record->handle = claimed;
            record->bytes = bytes;
            record->issued_host_ns = localmotion_monotonic_ns();
            if (localmotion_stream_interval_open(
                    lane->runtime, &record->interval, lane->stream
                ) == 0) {
                *handle = claimed;
            } else {
                record->handle = 0U;
                record = NULL;
            }
        }
    }

    const int failed = lane->to_kind == LOCALMOTION_POOL_DEVICE
        ? backend->copy_host_to_device(
              backend->state, destination, source, bytes, lane->stream
          )
        : backend->copy_device_to_host(
              backend->state, destination, source, bytes, lane->stream
          );
    if (failed != 0) {
        if (record != NULL) {
            localmotion_stream_interval_discard(lane->runtime, &record->interval);
            record->handle = 0U;
            *handle = 0U;
        }
        localmotion_lane_counted(&lane->failures, 1U);
        return failed;
    }
    if (record != NULL) {
        (void)localmotion_stream_interval_close(
            lane->runtime, &record->interval, lane->stream
        );
    }
    /* One chunk per copy: this lane hands the whole transfer to the backend
       and never splits it, so `chunks` equals `copies` by construction. */
    localmotion_lane_counted(&lane->copies, 1U);
    localmotion_lane_counted(&lane->chunks, 1U);
    localmotion_lane_counted(&lane->bytes, bytes);
    return 0;
}

static int pinned_host_device_join(LocalMotionLane *lane) {
    (void)lane; /* Every copy is already ordered on this lane's stream. */
    return 0;
}

static int pinned_host_device_signal(
    LocalMotionLane *lane, uint64_t handle, LocalMotionBackendEvent event
) {
    /* The stream orders the event behind the copies already on it, so this
       lane needs nothing from the handle. */
    (void)handle;
    localmotion_lane_counted(&lane->signals, 1U);
    return lane->backend->record_event(lane->backend->state, event, lane->stream);
}

static int pinned_host_device_synchronize(LocalMotionLane *lane) {
    return lane->backend->synchronize_stream(lane->backend->state, lane->stream);
}

static int pinned_host_device_transfer(
    LocalMotionLane *lane, uint64_t handle, LocalMotionLaneTransfer *transfer
) {
    PinnedHostDeviceLane *self = (PinnedHostDeviceLane *)lane;
    if (handle == 0U) {
        return -1;
    }
    MeasuredTransfer *record = slot_of(self, handle);
    if (record->handle != handle) {
        /* A stale or already retired handle has no timing record. */
        return -1;
    }
    uint64_t started = LOCALMOTION_LANE_NO_TIME;
    uint64_t finished = LOCALMOTION_LANE_NO_TIME;
    const int read = localmotion_stream_interval_read(
        lane->runtime, &record->interval, lane->runtime->trace_origin_event,
        &started, &finished
    );
    *transfer = (LocalMotionLaneTransfer){
        .issued_at_nanoseconds = localmotion_lane_origin_instant(
            lane->runtime, record->issued_host_ns
        ),
        .started_at_nanoseconds = read == 0 ? started : LOCALMOTION_LANE_NO_TIME,
        .finished_at_nanoseconds = read == 0 ? finished : LOCALMOTION_LANE_NO_TIME,
        .bytes = record->bytes,
        /* One enqueued copy is one chunk. The field is a transport's own
           granularity, not a unit shared with a lane that splits. */
        .chunks = 1U,
    };
    /* The query retires the handle. */
    localmotion_stream_interval_discard(lane->runtime, &record->interval);
    record->handle = 0U;
    return 0;
}

/*
 * No `timing`. This lane hands the backend a copy and returns, so the moment a
 * transfer *completes* is not something it observes -- an interval around the
 * copy is, and that is what `transfer` reports per transfer. Reporting a zero
 * duration here would be a lie, and a NULL entry is how the contract says so.
 */

/* The stream is the runtime's to destroy, along with the route that owns it. */
static void pinned_host_device_destroy(LocalMotionLane *lane) {
    PinnedHostDeviceLane *self = (PinnedHostDeviceLane *)lane;
    /* Any record never queried still holds two timing leases. */
    for (uint32_t index = 0U; index < LOCALMOTION_MEASURED_TRANSFERS_PER_LANE; ++index) {
        localmotion_stream_interval_discard(
            lane->runtime, &self->measured[index].interval
        );
    }
    free(self);
}

static const LocalMotionLaneOperations pinned_host_device_operations = {
    .wait = pinned_host_device_wait,
    .copy = pinned_host_device_copy,
    .join = pinned_host_device_join,
    .signal = pinned_host_device_signal,
    .synchronize = pinned_host_device_synchronize,
    .transfer = pinned_host_device_transfer,
    .destroy = pinned_host_device_destroy,
    .timing = NULL,
};

/*
 * Two entries, one per direction. The runtime calls this while building its
 * lane table, so the storage lives as long as the runtime and the descriptions
 * point into it. There is no configuration: direction is the pair of kinds
 * named right here, and `create` receives the runtime, so there is nothing
 * left to smuggle through.
 */
void localmotion_pinned_host_device_lanes_describe(
    LocalMotionRuntime *runtime, LocalMotionLaneDescription descriptions[2]
) {
    (void)runtime;
    descriptions[0] = (LocalMotionLaneDescription){
        .from_kind = LOCALMOTION_POOL_PINNED_HOST,
        .to_kind = LOCALMOTION_POOL_DEVICE,
        .operations = &pinned_host_device_operations,
        .create = pinned_host_device_create,
        .configuration = NULL,
    };
    descriptions[1] = (LocalMotionLaneDescription){
        .from_kind = LOCALMOTION_POOL_DEVICE,
        .to_kind = LOCALMOTION_POOL_PINNED_HOST,
        .operations = &pinned_host_device_operations,
        .create = pinned_host_device_create,
        .configuration = NULL,
    };
}
