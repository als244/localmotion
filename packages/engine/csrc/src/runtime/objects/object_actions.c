#include "internal.h"

typedef struct LocalMotionProjectedObjectState {
    uint64_t version;
    uint8_t execution_current;
    uint8_t spill_current;
} LocalMotionProjectedObjectState;

static LocalMotionProjectedObjectState projected_state_locked(
    const LocalMotionPlan *plan,
    LocalMotionObject *object
) {
    LocalMotionQueuedAction *tail = object->action_tail;
    if (tail != NULL && tail->scheduled_version ==
            object->authoritative_version) {
        return (LocalMotionProjectedObjectState){
            .version = tail->scheduled_version,
            .execution_current = tail->produces_current_execution,
            .spill_current = tail->produces_current_spill,
        };
    }

    const LocalMotionObjectLocation *execution =
        localmotion_plan_execution_location(plan, object);
    const LocalMotionObjectLocation *spill = localmotion_plan_spill_location(
        plan, object
    );
    return (LocalMotionProjectedObjectState){
        .version = object->authoritative_version,
        .execution_current =
            (object->residency == LOCALMOTION_OBJECT_EXECUTION_READY ||
             object->residency == LOCALMOTION_OBJECT_FETCHING) &&
            execution->lease != NULL &&
            execution->version == object->authoritative_version,
        .spill_current = spill->lease != NULL && spill->current &&
            spill->version == object->authoritative_version,
    };
}

static void append_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
) {
    action->object_previous = object->action_tail;
    action->object_next = NULL;
    if (object->action_tail == NULL) {
        object->action_head = action;
    } else {
        object->action_tail->object_next = action;
    }
    object->action_tail = action;
}

/* A write-back of this object still to copy: queued or in flight. */
static int has_pending_copy_locked(const LocalMotionObject *object) {
    for (const LocalMotionQueuedAction *queued = object->action_head;
         queued != NULL;
         queued = queued->object_next) {
        if (queued->kind == LOCALMOTION_RUNTIME_WRITE_BACK &&
            !queued->skips_copy) {
            return 1;
        }
    }
    return 0;
}

LocalMotionStatus localmotion_object_schedule_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
) {
    if (object == NULL || action == NULL || action->plan_owner == NULL ||
        action->object != object || action->object_previous != NULL ||
        action->object_next != NULL || action == object->action_head ||
        action == object->action_tail) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }

    const LocalMotionProjectedObjectState before = projected_state_locked(
        action->plan_owner, object
    );
    action->scheduled_version = before.version;
    action->produces_current_execution = 0U;
    action->produces_current_spill = 0U;
    action->skips_copy = 0U;
    action->retires_when_processed = 0U;

    switch (action->kind) {
        case LOCALMOTION_RUNTIME_FETCH:
            if (!before.spill_current || before.execution_current) {
                return LOCALMOTION_STATUS_PLAN_VIOLATION;
            }
            action->produces_current_execution = 1U;
            action->produces_current_spill =
                object->retain_spill_copy ? 1U : 0U;
            break;
        case LOCALMOTION_RUNTIME_RELEASE:
            if (!before.execution_current) {
                return LOCALMOTION_STATUS_PLAN_VIOLATION;
            }
            action->produces_current_spill = before.spill_current;
            action->retires_when_processed =
                has_pending_copy_locked(object) ? 1U : 0U;
            break;
        case LOCALMOTION_RUNTIME_EVICT:
            if (!before.execution_current) {
                return LOCALMOTION_STATUS_PLAN_VIOLATION;
            }
            action->produces_current_spill = 1U;
            break;
        case LOCALMOTION_RUNTIME_WRITE_BACK:
            if (!before.execution_current) {
                return LOCALMOTION_STATUS_PLAN_VIOLATION;
            }
            action->produces_current_execution = 1U;
            action->produces_current_spill = 1U;
            action->skips_copy = before.spill_current;
            break;
        default:
            return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }

    append_action_locked(object, action);
    return LOCALMOTION_STATUS_OK;
}

int localmotion_object_action_is_head_locked(
    const LocalMotionObject *object,
    const LocalMotionQueuedAction *action
) {
    return object != NULL && action != NULL && object->action_head == action;
}

int localmotion_object_reset_admitted_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
) {
    if (object == NULL || action == NULL || !action->admitted ||
        action->object != object || action->object_previous != NULL ||
        action->object_next != NULL) {
        return -1;
    }
    /*
     * Keep the admitted identity immutable. Fixed-layout dependencies retain
     * direct pointers to these records across invocations, so an aggregate
     * zero-and-rebuild would expose transient NULL identity to concurrent
     * readers. Only per-invocation state is reset here, under the object lock.
     */
    action->activation_generation = 0U;
    action->state = LOCALMOTION_ACTION_QUEUED;
    action->destination_lease = NULL;
    action->trigger_event = NULL;
    action->completion_event = NULL;
    action->dependency_event = NULL;
    action->owns_trace_label = 0U;
    action->has_completion_event = 0U;
    action->processing = 0U;
    action->active = 0U;
    action->produces_current_execution = 0U;
    action->produces_current_spill = 0U;
    action->skips_copy = 0U;
    action->retires_when_processed = 0U;
    action->handoff_lease = NULL;
    action->handoff_generation = 0U;
    action->caller_handoff_lease = NULL;
    action->caller_handoff_generation = 0U;
    action->scheduled_version = 0U;
    action->previous = NULL;
    action->next = NULL;
    action->object_previous = NULL;
    action->object_next = NULL;
    action->queue_previous = NULL;
    action->queue_next = NULL;
    action->queue_state = 0U;
    return 0;
}

void localmotion_object_note_fetch_queued_locked(LocalMotionObject *object) {
    if (object == NULL) {
        return;
    }
    (void)atomic_fetch_add_explicit(
        &object->unpublished_fetch_count, 1U, memory_order_release
    );
}

static int remove_unpublished_fetch_locked(LocalMotionObject *object) {
    if (object == NULL || atomic_load_explicit(
            &object->unpublished_fetch_count, memory_order_acquire
        ) == 0U) {
        return -1;
    }
    (void)atomic_fetch_sub_explicit(
        &object->unpublished_fetch_count, 1U, memory_order_release
    );
    return 0;
}

int localmotion_object_note_fetch_published_locked(
    LocalMotionObject *object
) {
    return remove_unpublished_fetch_locked(object);
}

int localmotion_object_note_fetch_discarded_locked(
    LocalMotionObject *object
) {
    return remove_unpublished_fetch_locked(object);
}

int localmotion_object_has_unpublished_fetch_locked(
    const LocalMotionObject *object
) {
    return object != NULL && atomic_load_explicit(
        &object->unpublished_fetch_count, memory_order_acquire
    ) != 0U;
}

int localmotion_object_remove_action_locked(
    LocalMotionObject *object,
    LocalMotionQueuedAction *action
) {
    if (object == NULL || action == NULL || action->object != object ||
        (action->object_previous == NULL && object->action_head != action) ||
        (action->object_next == NULL && object->action_tail != action)) {
        return -1;
    }
    if (action->object_previous == NULL) {
        object->action_head = action->object_next;
    } else {
        action->object_previous->object_next = action->object_next;
    }
    if (action->object_next == NULL) {
        object->action_tail = action->object_previous;
    } else {
        action->object_next->object_previous = action->object_previous;
    }
    action->object_previous = NULL;
    action->object_next = NULL;
    return 0;
}
