#define _GNU_SOURCE

#include "internal.h"

#include <stdint.h>
#include <stdlib.h>

void localmotion_notify_worker(LocalMotionRuntime *runtime) {
    (void)runtime;
}

static void release_action_claim(
    LocalMotionRuntime *runtime,
    LocalMotionQueuedAction *action
) {
    pthread_mutex_lock(&runtime->actions.lock);
    action->processing = 0U;
    pthread_mutex_unlock(&runtime->actions.lock);
}

static int handle_actions(LocalMotionRuntime *runtime) {
    const uint64_t limit = atomic_load_explicit(
        &runtime->actions.count, memory_order_acquire
    );
    int changed = 0;
    LocalMotionQueuedAction *cursor = NULL;
    for (uint64_t visited = 0U; visited < limit; ++visited) {
        pthread_mutex_lock(&runtime->actions.lock);
        LocalMotionQueuedAction *action = cursor == NULL
            ? runtime->actions.head
            : cursor;
        while (action != NULL && action->processing) {
            action = action->next;
        }
        if (action == NULL) {
            pthread_mutex_unlock(&runtime->actions.lock);
            break;
        }
        action->processing = 1U;
        cursor = action->next;
        pthread_mutex_unlock(&runtime->actions.lock);
        const int action_status = localmotion_action_handle(runtime, action);
        if (action_status < 0) {
            release_action_claim(runtime, action);
            return changed;
        }
        if (action_status < 2) {
            release_action_claim(runtime, action);
        }
        if (action_status != 0) {
            changed = 1;
        }
    }
    return changed;
}

void *localmotion_worker_main(void *pointer) {
    LocalMotionRuntime *runtime = pointer;
    localmotion_profiler_name_current_thread(
        &runtime->backend, "localmotion.wkr"
    );
    while (atomic_load_explicit(
        &runtime->worker_stop, memory_order_acquire
    ) == 0U) {
        uint64_t failure_object_id = LOCALMOTION_RUNTIME_NO_ID;
        uint64_t failure_allocation_id = LOCALMOTION_RUNTIME_NO_ID;
        /* Advance the FIFO completion frontier without holding pool locks. */
        const int completion_status = localmotion_completion_poll(
            runtime, &failure_object_id, &failure_allocation_id
        );
        if (completion_status < 0) {
            localmotion_latch_failure_locked(
                runtime,
                LOCALMOTION_STATUS_BACKEND_FAILURE,
                LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
                failure_object_id,
                failure_allocation_id,
                0U
            );
        }
        /* Reclaim completed leases while yielding pool priority to malloc. */
        const LocalMotionRetirementWork retirement_work =
            localmotion_handle_retirements(runtime);
        /* Dispatch or complete ready release, fetch, and evict actions. */
        int actions_changed = 0;
        if (!retirement_work.pool_busy &&
            localmotion_failure_status(runtime) == LOCALMOTION_STATUS_OK) {
            actions_changed = handle_actions(runtime);
        }
        /* Failed actions remain parked while the always-active worker polls. */
        if (localmotion_failure_status(runtime) != LOCALMOTION_STATUS_OK) {
            localmotion_cpu_relax();
            continue;
        }
        if (!actions_changed && completion_status == 0 &&
            !retirement_work.pool_busy) {
            localmotion_cpu_relax();
        }
    }
    return NULL;
}
