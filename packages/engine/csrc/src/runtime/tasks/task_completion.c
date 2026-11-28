/* Retain one completion event per producer, shared by all dependent streams. */
#include "../internal.h"

LocalMotionStatus localmotion_task_publish_completion(
    const LocalMotionTaskRecord *record, LocalMotionEventLease *event
) {
    if (!record->completion_required) {
        return LOCALMOTION_STATUS_OK;
    }
    LocalMotionTaskRecord *task = (LocalMotionTaskRecord *)record;
    LocalMotionRuntime *runtime = task->plan_owner->runtime;
    const uint64_t invocation = localmotion_current_task_invocation(runtime);
    if (event == NULL || invocation == 0U) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    localmotion_event_lease_retain(event);
    pthread_mutex_lock(&task->completion_lock);
    LocalMotionEventLease *previous = task->completion_event;
    task->completion_event = event;
    task->completion_invocation = invocation;
    pthread_mutex_unlock(&task->completion_lock);
    if (previous != NULL && localmotion_event_lease_release(runtime, previous) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    localmotion_notify_worker(runtime);
    return LOCALMOTION_STATUS_OK;
}

int localmotion_task_snapshot_completion(
    LocalMotionTaskRecord *task, uint64_t invocation, LocalMotionEventLease **event
) {
    *event = NULL;
    if (invocation == 0U) {
        return -1;
    }
    pthread_mutex_lock(&task->completion_lock);
    int ready = 0;
    if (task->completion_invocation > invocation) {
        ready = -1;
    } else if (task->completion_invocation == invocation && task->completion_event != NULL) {
        *event = task->completion_event;
        localmotion_event_lease_retain(*event);
        ready = 1;
    }
    pthread_mutex_unlock(&task->completion_lock);
    return ready;
}
