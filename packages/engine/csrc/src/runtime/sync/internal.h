#ifndef LOCALMOTION_RUNTIME_SYNC_INTERNAL_H
#define LOCALMOTION_RUNTIME_SYNC_INTERNAL_H

/*
 * Events, completion tracking and the quiescence notification.
 *
 * An event lease is a reference-counted handle on one backend event. Nothing
 * here decides when memory becomes reusable: a completed event says only that
 * the backend finished, and the owning pool commits the matching lease
 * transition under its own lock.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

typedef struct LocalMotionEventLease LocalMotionEventLease;
typedef struct LocalMotionEventPool LocalMotionEventPool;

struct LocalMotionEventLease {
    LocalMotionBackendEvent event;
    uint64_t generation;
    uint64_t completion_object_id;
    uint64_t completion_allocation_id;
    _Atomic uint32_t references;
    /*
     * The backend has reported that the event completed. This is deliberately
     * not a memory-availability flag: a range becomes reusable only when its
     * owning MemoryPool commits the matching lease transition under pool.lock.
     */
    _Atomic uint8_t backend_complete;
    struct LocalMotionEventLease *completion_next;
    struct LocalMotionEventLease *free_next;
    uint8_t pool_owned;
    /* The backend event is created once and kept across leases. */
    uint8_t has_event;
    LocalMotionEventPool *pool;
    uint8_t completion_linked;
};

typedef struct LocalMotionEventPoolBlock {
    LocalMotionEventLease *leases;
    uint64_t count;
    struct LocalMotionEventPoolBlock *next;
} LocalMotionEventPoolBlock;

/*
 * Owns reusable neutral event records. Backend event handles are still leased
 * through the synchronization backend, whose implementation may maintain its
 * own driver-event pool. Explicit cold-path reserve calls may grow this owner;
 * once reserved, a hot-path shortage fails instead of allocating from libc.
 */
struct LocalMotionEventPool {
    pthread_mutex_t lock;
    LocalMotionEventPoolBlock *blocks;
    LocalMotionEventLease *free_head;
    uint64_t capacity;
    uint64_t available;
    uint64_t in_use;
    uint64_t peak_in_use;
    uint64_t growth_rejections;
    /* Backend events created for this pool's leases. */
    uint64_t driver_creates;
    uint8_t initialized;
    uint8_t sealed;
    /* Whether this pool's events carry device timestamps. */
    uint8_t timing;
};

typedef struct LocalMotionCompletionStream {
    LocalMotionBackendStream stream;
    LocalMotionEventLease *head;
    LocalMotionEventLease *tail;
    uint64_t next_poll_timestamp_ns;
    struct LocalMotionCompletionStream *next;
} LocalMotionCompletionStream;

typedef struct LocalMotionCompletionTracker {
    pthread_mutex_t lock;
    LocalMotionCompletionStream *streams;
    uint64_t pending;
} LocalMotionCompletionTracker;

/*
 * Owns only the quiescence notification consumed by runtime_wait_idle. The
 * final action and retirement transitions advance this epoch after their
 * counters reach zero. It deliberately does not drive the worker thread or
 * alter transfer/retirement dispatch cadence.
 */
typedef struct LocalMotionIdleWakeup {
    pthread_mutex_t lock;
    pthread_cond_t condition;
    uint64_t epoch;
    uint8_t initialized;
} LocalMotionIdleWakeup;

int localmotion_idle_wakeup_initialize(
    LocalMotionIdleWakeup *wakeup
);

void localmotion_idle_wakeup_destroy(LocalMotionIdleWakeup *wakeup);

void localmotion_idle_notify(LocalMotionRuntime *runtime);

int localmotion_event_pool_initialize(LocalMotionEventPool *pool, uint8_t timing);
void localmotion_event_pool_destroy(
    LocalMotionRuntime *runtime,
    LocalMotionEventPool *pool
);
LocalMotionStatus localmotion_event_pool_reserve(
    LocalMotionRuntime *runtime,
    LocalMotionEventPool *pool,
    uint64_t minimum_free_leases
);

LocalMotionStatus localmotion_event_lease_create_locked(
    LocalMotionRuntime *runtime,
    LocalMotionEventLease **lease
);

/* A lease from any pool of the runtime: the dependency pool by default, the
   timing pool for stream intervals. */
LocalMotionStatus localmotion_event_lease_acquire(
    LocalMotionRuntime *runtime,
    LocalMotionEventPool *pool,
    LocalMotionEventLease **output
);
void localmotion_event_lease_retain(LocalMotionEventLease *lease);
int localmotion_event_lease_is_complete(const LocalMotionEventLease *lease);
int localmotion_event_lease_release(
    LocalMotionRuntime *runtime,
    LocalMotionEventLease *lease
);
int localmotion_event_lease_query(
    LocalMotionRuntime *runtime,
    LocalMotionEventLease *lease,
    int *complete
);

int localmotion_completion_tracker_initialize(
    LocalMotionCompletionTracker *tracker
);
void localmotion_completion_tracker_destroy(
    LocalMotionRuntime *runtime,
    LocalMotionCompletionTracker *tracker
);
LocalMotionStatus localmotion_completion_submit(
    LocalMotionRuntime *runtime,
    LocalMotionBackendStream stream,
    LocalMotionEventLease *event,
    uint64_t object_id,
    uint64_t allocation_id
);
int localmotion_completion_poll(
    LocalMotionRuntime *runtime,
    uint64_t *failure_object_id,
    uint64_t *failure_allocation_id
);


/*
 * One interval of work on a backend stream, bracketed by two timing events
 * and read as nanoseconds from an origin event on the same device timeline.
 *
 * Open records the start on the stream, close records the end, read measures
 * both from the origin once the work has completed, and discard returns the
 * events to the backend. An interval that fails to open stays empty, and
 * every operation on an empty interval is a no-op, so a caller that traces
 * conditionally never branches on failure. The events come from the
 * synchronization backend's timing pool and are never used for dependencies.
 */
typedef struct LocalMotionStreamInterval {
    LocalMotionEventLease *start;
    LocalMotionEventLease *end;
    uint8_t open;
} LocalMotionStreamInterval;

int localmotion_stream_interval_open(
    LocalMotionRuntime *runtime,
    LocalMotionStreamInterval *interval,
    LocalMotionBackendStream stream
);
int localmotion_stream_interval_close(
    LocalMotionRuntime *runtime,
    LocalMotionStreamInterval *interval,
    LocalMotionBackendStream stream
);
/* 0 with both times on success; 1 while the work is still running; -1 when
 * the interval is empty or the backend cannot measure it. */
int localmotion_stream_interval_read(
    LocalMotionRuntime *runtime,
    const LocalMotionStreamInterval *interval,
    LocalMotionBackendEvent origin,
    uint64_t *start_ns,
    uint64_t *end_ns
);
void localmotion_stream_interval_discard(
    LocalMotionRuntime *runtime,
    LocalMotionStreamInterval *interval
);

/* The backend event a timing marker records on: what trace_begin measures
 * transfer intervals from. Library-private; a caller holds the marker. */
LocalMotionBackendEvent localmotion_timing_marker_event(
    const LocalMotionTimingMarker *marker
);

#endif
