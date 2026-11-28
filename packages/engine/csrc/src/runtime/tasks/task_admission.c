/* Admitting a task into a plan. */
#include "../internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static LocalMotionStatus admit_record(
    LocalMotionPlan *plan,
    const LocalMotionTaskDescription *description,
    const LocalMotionTaskRecord **result
) {
    if (plan == NULL || description == NULL ||
        (description->trace_label != NULL &&
         strnlen(
             description->trace_label,
             LOCALMOTION_RUNTIME_TRACE_LABEL_MAX_BYTES + 1U
         ) > LOCALMOTION_RUNTIME_TRACE_LABEL_MAX_BYTES) ||
        (description->input_count != 0U &&
         description->input_object_ids == NULL) ||
        (description->update_count != 0U && description->updates == NULL) ||
        (description->publication_count != 0U &&
         description->publications == NULL) ||
        (description->action_count != 0U && description->actions == NULL) ||
        (description->allocation_contract_step_count != 0U &&
         description->allocation_contract_steps == NULL) ||
        !localmotion_task_valid_allocation_contract(description) ||
        (description->maximum_requested_allocation_bytes != 0U &&
         description->live_requested_allocation_limit_bytes != 0U &&
         description->maximum_requested_allocation_bytes >
             description->live_requested_allocation_limit_bytes) ||
        (description->maximum_charged_allocation_bytes != 0U &&
         description->live_charged_allocation_limit_bytes != 0U &&
         description->maximum_charged_allocation_bytes >
             description->live_charged_allocation_limit_bytes) ||
        (description->dynamic_scratch_maximum_allocation_bytes != 0U &&
         description->dynamic_scratch_live_limit_bytes != 0U &&
         description->dynamic_scratch_maximum_allocation_bytes >
             description->dynamic_scratch_live_limit_bytes)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionRuntime *runtime = plan->runtime;
    LocalMotionStatus status = localmotion_current_status_locked(runtime);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    for (uint32_t index = 0U; index < description->action_count; ++index) {
        for (uint32_t previous = 0U; previous < index; ++previous) {
            if (description->actions[previous].object_id ==
                description->actions[index].object_id) {
                return LOCALMOTION_STATUS_PLAN_VIOLATION;
            }
        }
    }
    LocalMotionTaskRecord *created = localmotion_task_create_record(
        plan, description
    );
    if (created == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionTaskTable *table = &plan->tasks;
    pthread_rwlock_wrlock(&table->lock);
    LocalMotionTaskRecord *existing = localmotion_task_find_unlocked(
        table, description->task_id
    );
    if (existing != NULL) {
        const int matches = localmotion_task_same_description(
            existing, description
        );
        pthread_rwlock_unlock(&table->lock);
        localmotion_task_destroy_record(created);
        if (matches && result != NULL) {
            *result = existing;
        }
        return matches
            ? LOCALMOTION_STATUS_OK
            : LOCALMOTION_STATUS_INVALID_STATE;
    }
    const uint64_t bucket = localmotion_task_bucket(table, created->task_id);
    created->hash_next = table->by_id[bucket];
    table->by_id[bucket] = created;
    created->ownership_next = table->owned_head;
    table->owned_head = created;
    pthread_rwlock_unlock(&table->lock);
    if (result != NULL) {
        *result = created;
    }
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_plan_admit_task(
    LocalMotionPlan *plan,
    const LocalMotionTaskDescription *description,
    const LocalMotionTaskHandle **handle
) {
    if (handle == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *handle = NULL;
    const LocalMotionTaskRecord *record = NULL;
    const LocalMotionStatus status = admit_record(plan, description, &record);
    if (status == LOCALMOTION_STATUS_OK) {
        *handle = record;
    }
    return status;
}

uint64_t localmotion_task_id(const LocalMotionTaskHandle *handle) {
    const LocalMotionTaskRecord *record = handle;
    return record == NULL ? LOCALMOTION_RUNTIME_NO_ID : record->task_id;
}

const char *localmotion_task_trace_label(const LocalMotionTaskHandle *handle) {
    const LocalMotionTaskRecord *record = handle;
    return record == NULL ? NULL : record->trace_label;
}

LocalMotionStatus localmotion_plan_clear_tasks(
    LocalMotionPlan *plan
) {
    if (plan == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_plan_wait_idle(plan);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    if (atomic_load_explicit(
            &plan->active_task_scopes, memory_order_acquire
        ) != 0U ||
        atomic_load_explicit(
            &plan->pending_actions, memory_order_acquire
        ) != 0U ||
        atomic_load_explicit(
            &plan->pending_retirements, memory_order_acquire
        ) != 0U) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    status = localmotion_fixed_layout_clear(plan);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    localmotion_object_acquisitions_clear(plan);
    localmotion_task_table_clear(&plan->tasks);
    localmotion_plan_object_table_clear(&plan->object_bindings);
    return LOCALMOTION_STATUS_OK;
}
