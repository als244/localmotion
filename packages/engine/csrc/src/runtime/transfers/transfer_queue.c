#include "../internal.h"


int localmotion_transfer_queue_initialize(LocalMotionTransferQueue *queue) {
    if (queue == NULL || pthread_mutex_init(&queue->lock, NULL) != 0) {
        return -1;
    }
    queue->lock_initialized = 1U;
    return 0;
}

void localmotion_transfer_queue_destroy(LocalMotionTransferQueue *queue) {
    if (queue == NULL || !queue->lock_initialized) {
        return;
    }
    queue->pending_head = NULL;
    queue->pending_tail = NULL;
    queue->inflight_head = NULL;
    queue->inflight_tail = NULL;
    atomic_store_explicit(&queue->inflight_count, 0U, memory_order_relaxed);
    pthread_mutex_destroy(&queue->lock);
    queue->lock_initialized = 0U;
}

LocalMotionTransferQueue *localmotion_transfer_queue_for_action(
    LocalMotionRuntime *runtime,
    const LocalMotionQueuedAction *action
) {
    (void)runtime;
    if (action == NULL || action->route == NULL ||
        action->kind == LOCALMOTION_RUNTIME_RELEASE ||
        (action->kind == LOCALMOTION_RUNTIME_WRITE_BACK &&
         action->skips_copy)) {
        return NULL;
    }
    return &action->route->queue;
}

void localmotion_transfer_queue_enqueue(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return;
    }
    pthread_mutex_lock(&queue->lock);
    action->queue_previous = queue->pending_tail;
    action->queue_next = NULL;
    action->queue_state = LOCALMOTION_QUEUE_PENDING;
    if (queue->pending_tail == NULL) {
        queue->pending_head = action;
    } else {
        queue->pending_tail->queue_next = action;
    }
    queue->pending_tail = action;
    pthread_mutex_unlock(&queue->lock);
}

int localmotion_transfer_queue_claim(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return 0;
    }
    pthread_mutex_lock(&queue->lock);
    if (queue->pending_head != action ||
        action->queue_state != LOCALMOTION_QUEUE_PENDING) {
        pthread_mutex_unlock(&queue->lock);
        return 0;
    }
    queue->pending_head = action->queue_next;
    if (queue->pending_head == NULL) {
        queue->pending_tail = NULL;
    } else {
        queue->pending_head->queue_previous = NULL;
    }
    action->queue_previous = NULL;
    action->queue_next = NULL;
    action->queue_state = LOCALMOTION_QUEUE_NONE;
    pthread_mutex_unlock(&queue->lock);
    return 1;
}

/*
 * Put a claimed action back at the head it came from, still pending. For a lane
 * whose `wait` cannot enqueue a dependency and asks to be retried: the action
 * has already been popped, and it has to go back in front rather than behind,
 * or the queue's order stops being the order the boundaries triggered.
 */
void localmotion_transfer_queue_return(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return;
    }
    pthread_mutex_lock(&queue->lock);
    action->queue_previous = NULL;
    action->queue_next = queue->pending_head;
    if (queue->pending_head != NULL) {
        queue->pending_head->queue_previous = action;
    } else {
        queue->pending_tail = action;
    }
    queue->pending_head = action;
    action->queue_state = LOCALMOTION_QUEUE_PENDING;
    pthread_mutex_unlock(&queue->lock);
}

void localmotion_transfer_queue_publish_inflight(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return;
    }
    pthread_mutex_lock(&queue->lock);
    action->queue_previous = queue->inflight_tail;
    action->queue_next = NULL;
    action->queue_state = LOCALMOTION_QUEUE_INFLIGHT;
    if (queue->inflight_tail == NULL) {
        queue->inflight_head = action;
    } else {
        queue->inflight_tail->queue_next = action;
    }
    queue->inflight_tail = action;
    atomic_fetch_add_explicit(&queue->inflight_count, 1U, memory_order_relaxed);
    pthread_mutex_unlock(&queue->lock);
}

int localmotion_transfer_queue_is_inflight_head(
    LocalMotionTransferQueue *queue,
    const LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return 0;
    }
    pthread_mutex_lock(&queue->lock);
    const int is_head = queue->inflight_head == action &&
        action->queue_state == LOCALMOTION_QUEUE_INFLIGHT;
    pthread_mutex_unlock(&queue->lock);
    return is_head;
}

int localmotion_transfer_queue_complete(
    LocalMotionTransferQueue *queue,
    LocalMotionQueuedAction *action
) {
    if (queue == NULL || action == NULL) {
        return -1;
    }
    pthread_mutex_lock(&queue->lock);
    if (queue->inflight_head != action ||
        action->queue_state != LOCALMOTION_QUEUE_INFLIGHT) {
        pthread_mutex_unlock(&queue->lock);
        return -1;
    }
    queue->inflight_head = action->queue_next;
    if (queue->inflight_head == NULL) {
        queue->inflight_tail = NULL;
    } else {
        queue->inflight_head->queue_previous = NULL;
    }
    action->queue_previous = NULL;
    action->queue_next = NULL;
    action->queue_state = LOCALMOTION_QUEUE_NONE;
    atomic_fetch_sub_explicit(&queue->inflight_count, 1U, memory_order_relaxed);
    pthread_mutex_unlock(&queue->lock);
    return 0;
}
