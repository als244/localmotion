
#include "../internal.h"
#include "../../common/platform.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int stream_equal(
    LocalMotionBackendStream left,
    LocalMotionBackendStream right
) {
    return memcmp(&left, &right, sizeof(left)) == 0;
}

int localmotion_completion_tracker_initialize(
    LocalMotionCompletionTracker *tracker
) {
    if (tracker == NULL) {
        return -1;
    }
    *tracker = (LocalMotionCompletionTracker){0};
    return pthread_mutex_init(&tracker->lock, NULL);
}

void localmotion_completion_tracker_destroy(
    LocalMotionRuntime *runtime,
    LocalMotionCompletionTracker *tracker
) {
    if (runtime == NULL || tracker == NULL) {
        return;
    }
    LocalMotionCompletionStream *stream = tracker->streams;
    while (stream != NULL) {
        LocalMotionCompletionStream *next_stream = stream->next;
        LocalMotionEventLease *event = stream->head;
        while (event != NULL) {
            LocalMotionEventLease *next_event = event->completion_next;
            event->completion_next = NULL;
            event->completion_linked = 0U;
            (void)localmotion_event_lease_release(runtime, event);
            event = next_event;
        }
        free(stream);
        stream = next_stream;
    }
    tracker->streams = NULL;
    tracker->pending = 0U;
    pthread_mutex_destroy(&tracker->lock);
}

LocalMotionStatus localmotion_completion_submit(
    LocalMotionRuntime *runtime,
    LocalMotionBackendStream stream,
    LocalMotionEventLease *event,
    uint64_t object_id,
    uint64_t allocation_id
) {
    if (runtime == NULL || event == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionCompletionTracker *tracker = &runtime->completions;
    pthread_mutex_lock(&tracker->lock);
    if (event->completion_linked) {
        pthread_mutex_unlock(&tracker->lock);
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionCompletionStream *owner = tracker->streams;
    while (owner != NULL && !stream_equal(owner->stream, stream)) {
        owner = owner->next;
    }
    if (owner == NULL) {
        owner = calloc(1U, sizeof(*owner));
        if (owner == NULL) {
            pthread_mutex_unlock(&tracker->lock);
            return LOCALMOTION_STATUS_INTERNAL_FAILURE;
        }
        owner->stream = stream;
        owner->next = tracker->streams;
        tracker->streams = owner;
    }
    event->completion_object_id = object_id;
    event->completion_allocation_id = allocation_id;
    event->completion_next = NULL;
    event->completion_linked = 1U;
    localmotion_event_lease_retain(event);
    if (owner->tail == NULL) {
        owner->head = event;
    } else {
        owner->tail->completion_next = event;
    }
    owner->tail = event;
    ++tracker->pending;
    pthread_mutex_unlock(&tracker->lock);
    return LOCALMOTION_STATUS_OK;
}

int localmotion_completion_poll(
    LocalMotionRuntime *runtime,
    uint64_t *failure_object_id,
    uint64_t *failure_allocation_id
) {
    if (runtime == NULL ||
        failure_object_id == NULL || failure_allocation_id == NULL) {
        return -1;
    }
    *failure_object_id = LOCALMOTION_RUNTIME_NO_ID;
    *failure_allocation_id = LOCALMOTION_RUNTIME_NO_ID;
    int changed = 0;
    const uint64_t now = localmotion_monotonic_ns();
    LocalMotionCompletionTracker *tracker = &runtime->completions;

    pthread_mutex_lock(&tracker->lock);
    LocalMotionCompletionStream *stream = tracker->streams;
    pthread_mutex_unlock(&tracker->lock);
    while (stream != NULL) {
        for (;;) {
            pthread_mutex_lock(&tracker->lock);
            LocalMotionEventLease *event = stream->head;
            const uint64_t due = stream->next_poll_timestamp_ns;
            if (event != NULL && (due == 0U || due <= now)) {
                localmotion_event_lease_retain(event);
            }
            pthread_mutex_unlock(&tracker->lock);
            if (event == NULL) {
                break;
            }
            if (due != 0U && due > now) {
                /* Not due yet. The per-stream timestamp is the whole of the
                   cadence: nothing needs to be told how long is left, because
                   the caller does not sleep. */
                break;
            }

            int complete = 0;
            const int query_status = localmotion_event_lease_query(
                runtime, event, &complete
            );
            pthread_mutex_lock(&tracker->lock);
            if (stream->head != event) {
                pthread_mutex_unlock(&tracker->lock);
                (void)localmotion_event_lease_release(runtime, event);
                continue;
            }
            if (query_status != 0) {
                *failure_object_id = event->completion_object_id;
                *failure_allocation_id = event->completion_allocation_id;
                pthread_mutex_unlock(&tracker->lock);
                (void)localmotion_event_lease_release(runtime, event);
                return -1;
            }
            if (!complete) {
                stream->next_poll_timestamp_ns =
                    now + runtime->worker_poll_nanoseconds;
                pthread_mutex_unlock(&tracker->lock);
                (void)localmotion_event_lease_release(runtime, event);
                break;
            }
            stream->head = event->completion_next;
            if (stream->head == NULL) {
                stream->tail = NULL;
            }
            event->completion_next = NULL;
            event->completion_linked = 0U;
            stream->next_poll_timestamp_ns = 0U;
            if (tracker->pending != 0U) {
                --tracker->pending;
            }
            pthread_mutex_unlock(&tracker->lock);
            (void)localmotion_event_lease_release(runtime, event);
            (void)localmotion_event_lease_release(runtime, event);
            changed = 1;
        }
        stream = stream->next;
    }
    return changed;
}
