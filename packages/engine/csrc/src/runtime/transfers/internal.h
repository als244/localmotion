#ifndef LOCALMOTION_RUNTIME_TRANSFERS_INTERNAL_H
#define LOCALMOTION_RUNTIME_TRANSFERS_INTERNAL_H

/*
 * Transfer queues and routes.
 *
 * A route pairs a source and destination pool with the backend stream that
 * moves bytes between them; its queue orders the actions issued on it.
 *
 * "Queue" and not "queue": the queue is the thing that moves the bytes, and a
 * route names exactly one. What this directory owns is the ordering in front
 * of it.
 */

#include <pthread.h>
#include <stdint.h>

#include <localmotion/runtime.h>

/* Per-lane trace capacity. Each measured transfer needs two timing events. */
#define LOCALMOTION_MEASURED_TRANSFERS_PER_LANE 1024U

typedef struct LocalMotionQueuedAction LocalMotionQueuedAction;
typedef struct LocalMotionRouteState LocalMotionRouteState;

/*
 * A route's transfers are dispatched in the order their boundaries triggered
 * them. The fetch stream may copy one object ahead of the collective
 * stream. Publication and retirement still follow a single FIFO.
 */
/* Where an action sits in its queue. On the action as `queue_state`, declared
   here because the queue owns the vocabulary and its canary asserts on it. */
enum {
    LOCALMOTION_QUEUE_NONE = 0,
    LOCALMOTION_QUEUE_PENDING = 1,
    LOCALMOTION_QUEUE_INFLIGHT = 2,
};

typedef struct LocalMotionTransferQueue {
    pthread_mutex_t lock;
    LocalMotionQueuedAction *pending_head;
    LocalMotionQueuedAction *pending_tail;
    LocalMotionQueuedAction *inflight_head;
    LocalMotionQueuedAction *inflight_tail;
    /* How many actions are in flight, read without the lock so the worker can
       skip polling a lane that has nothing to report. The list above is the
       truth; this is the same fact in a form a hot loop can afford. */
    _Atomic uint32_t inflight_count;
    uint8_t lock_initialized;
} LocalMotionTransferQueue;

enum {
    LOCALMOTION_FETCH_ROUTE_ID = 0U,
    LOCALMOTION_EVICT_ROUTE_ID = 1U,
    LOCALMOTION_TRANSFER_FETCH = 0U,
    LOCALMOTION_TRANSFER_EVICT = 1U,
};

struct LocalMotionRouteState {
    uint32_t source_pool_id;
    uint32_t destination_pool_id;
    LocalMotionTransferQueue queue;
    LocalMotionBackendStream stream;
    /* What moves this route's bytes, resolved from its two pools' kinds at
       create. Every lane is handed the stream above in its common struct and
       issues its copies, waits and signals there. */
    LocalMotionLane *lane;
    const LocalMotionLaneOperations *operations;
    uint8_t stream_created;
};

/* The built-in entries carry no configuration: a lane reads its direction from
   the pair of kinds in its common struct, which the runtime fills. */
void localmotion_pinned_host_device_lanes_describe(
    LocalMotionRuntime *runtime, LocalMotionLaneDescription descriptions[2]
);

/*
 * Every lane the runtime can resolve: the built-ins first, then whatever the
 * config registered. One lookup serves both, which is the point -- there is no
 * branch asking whether a route is local.
 */
typedef struct LocalMotionLaneTable {
    LocalMotionLaneDescription *entries;
    uint32_t count;
} LocalMotionLaneTable;

int localmotion_lane_table_initialize(
    LocalMotionLaneTable *table,
    LocalMotionRuntime *runtime,
    const LocalMotionLaneDescription *registered,
    uint32_t registered_count
);
void localmotion_lane_table_destroy(LocalMotionLaneTable *table);

/* The lane for a directional pool-kind pair, or NULL if none serves it. */
const LocalMotionLaneDescription *localmotion_lane_for_kinds(
    const LocalMotionLaneTable *table, uint8_t from_kind, uint8_t to_kind
);

int localmotion_transfer_profiles_initialize(LocalMotionRuntime *runtime);

void localmotion_transfer_profiles_destroy(LocalMotionRuntime *runtime);

int localmotion_transfer_queue_initialize(LocalMotionTransferQueue *queue);

void localmotion_transfer_queue_destroy(LocalMotionTransferQueue *queue);

LocalMotionTransferQueue *localmotion_transfer_queue_for_action(
    LocalMotionRuntime *runtime,
    const LocalMotionQueuedAction *action
);

void localmotion_transfer_queue_enqueue(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
);

int localmotion_transfer_queue_claim(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
);

/* Put a claimed action back at its head, still pending, for a lane that asked
   to be retried. */
void localmotion_transfer_queue_return(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
);

void localmotion_transfer_queue_publish_inflight(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
);

int localmotion_transfer_queue_is_inflight_head(
    LocalMotionTransferQueue *queue,
    const LocalMotionQueuedAction *action
);

int localmotion_transfer_queue_complete(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
);

#endif
