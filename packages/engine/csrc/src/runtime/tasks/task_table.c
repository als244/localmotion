/* The task table: buckets, lookup, and the records it owns. */
#include "../internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char *localmotion_copy_action_trace_label(
    const LocalMotionRuntimeAction *action,
    uint64_t task_id,
    uint64_t size_bytes
) {
    if (action->trace_label != NULL) {
        const size_t length = strnlen(
            action->trace_label,
            LOCALMOTION_RUNTIME_TRACE_LABEL_MAX_BYTES + 1U
        );
        if (length > LOCALMOTION_RUNTIME_TRACE_LABEL_MAX_BYTES) {
            return NULL;
        }
        char *copy = malloc(length + 1U);
        if (copy == NULL) {
            return NULL;
        }
        memcpy(copy, action->trace_label, length + 1U);
        return copy;
    }
    const char *operation = action->kind == LOCALMOTION_RUNTIME_FETCH
        ? "fetch"
        : action->kind == LOCALMOTION_RUNTIME_EVICT ? "evict"
        : action->kind == LOCALMOTION_RUNTIME_WRITE_BACK ? "write_back"
        : "release";
    char fallback[256];
    const int written = snprintf(
        fallback,
        sizeof(fallback),
        "localmotion.runtime.transfer.%s.object_%llu.bytes_%llu.trigger_task_%llu",
        operation,
        (unsigned long long)action->object_id,
        (unsigned long long)size_bytes,
        (unsigned long long)task_id
    );
    if (written < 0 || (size_t)written >= sizeof(fallback)) {
        return NULL;
    }
    return strdup(fallback);
}

uint64_t localmotion_task_bucket(
    const LocalMotionTaskTable *table,
    uint64_t task_id
) {
    task_id ^= task_id >> 33U;
    task_id *= UINT64_C(0xff51afd7ed558ccd);
    task_id ^= task_id >> 33U;
    return task_id % table->bucket_count;
}

LocalMotionTaskRecord *localmotion_task_find_unlocked(
    const LocalMotionTaskTable *table,
    uint64_t task_id
) {
    if (table->by_id == NULL || table->bucket_count == 0U) {
        return NULL;
    }
    const uint64_t bucket = localmotion_task_bucket(table, task_id);
    for (LocalMotionTaskRecord *record = table->by_id[bucket];
         record != NULL; record = record->hash_next) {
        if (record->task_id == task_id) {
            return record;
        }
    }
    return NULL;
}

void localmotion_task_destroy_record(LocalMotionTaskRecord *record) {
    if (record == NULL) {
        return;
    }
    if (record->completion_event != NULL) {
        (void)localmotion_event_lease_release(
            record->plan_owner->runtime, record->completion_event
        );
    }
    if (record->completion_lock_initialized) {
        pthread_mutex_destroy(&record->completion_lock);
    }
    for (uint32_t index = 0U; index < record->input_count; ++index) {
        localmotion_object_release(record->inputs[index]);
    }
    for (uint32_t index = 0U; index < record->update_count; ++index) {
        localmotion_object_release(record->updates[index].object);
    }
    for (uint32_t index = 0U; index < record->publication_count; ++index) {
        localmotion_object_release(record->publications[index].object);
    }
    for (uint32_t index = 0U; index < record->action_count; ++index) {
        localmotion_object_release(record->actions[index].object);
        free(record->actions[index].trace_label);
    }
    free(record->inputs);
    free(record->input_plan_object_ids);
    free(record->input_consistency);
    free(record->unique_inputs);
    free(record->input_unique_indices);
    free(record->unique_first_positions);
    free(record->input_bindings);
    free(record->updates);
    free(record->publications);
    free(record->actions);
    free(record->queued_actions);
    free(record->release_bindings);
    free(record->allocation_contract_steps);
    free(record->allocation_contract_states);
    free(record->trace_label);
    free(record);
}

int localmotion_task_compare_release_bindings(const void *left, const void *right) {
    const LocalMotionTaskReleaseBinding *lhs = left;
    const LocalMotionTaskReleaseBinding *rhs = right;
    const uintptr_t lhs_object = (uintptr_t)lhs->object;
    const uintptr_t rhs_object = (uintptr_t)rhs->object;
    return lhs_object < rhs_object ? -1 : lhs_object > rhs_object ? 1 : 0;
}

LocalMotionQueuedAction *localmotion_task_release_action(
    const LocalMotionTaskRecord *record,
    const LocalMotionObject *object
) {
    if (record == NULL || object == NULL) {
        return NULL;
    }
    uint32_t lower = 0U;
    uint32_t upper = record->release_binding_count;
    const uintptr_t key = (uintptr_t)object;
    while (lower < upper) {
        const uint32_t middle = lower + (upper - lower) / 2U;
        const uintptr_t candidate =
            (uintptr_t)record->release_bindings[middle].object;
        if (candidate < key) {
            lower = middle + 1U;
        } else {
            upper = middle;
        }
    }
    return lower < record->release_binding_count &&
            record->release_bindings[lower].object == object
        ? record->release_bindings[lower].action
        : NULL;
}

void localmotion_task_clear_pending_handoffs(
    const LocalMotionTaskRecord *record
) {
    if (record == NULL) {
        return;
    }
    for (uint32_t index = 0U; index < record->release_binding_count; ++index) {
        LocalMotionQueuedAction *action =
            record->release_bindings[index].action;
        if (!action->active) {
            action->handoff_lease = NULL;
            action->handoff_generation = 0U;
        }
    }
}

int localmotion_task_table_initialize(
    LocalMotionTaskTable *table,
    uint64_t bucket_count
) {
    if (table == NULL || bucket_count == 0U || bucket_count > SIZE_MAX) {
        return -1;
    }
    if (pthread_rwlock_init(&table->lock, NULL) != 0) {
        return -1;
    }
    table->lock_initialized = 1U;
    table->by_id = calloc((size_t)bucket_count, sizeof(*table->by_id));
    if (table->by_id == NULL) {
        pthread_rwlock_destroy(&table->lock);
        table->lock_initialized = 0U;
        return -1;
    }
    table->bucket_count = bucket_count;
    return 0;
}

void localmotion_task_table_destroy(LocalMotionTaskTable *table) {
    if (table == NULL) {
        return;
    }
    LocalMotionTaskRecord *record = table->owned_head;
    while (record != NULL) {
        LocalMotionTaskRecord *next = record->ownership_next;
        localmotion_task_destroy_record(record);
        record = next;
    }
    free(table->by_id);
    if (table->lock_initialized) {
        pthread_rwlock_destroy(&table->lock);
    }
    *table = (LocalMotionTaskTable){0};
}

void localmotion_task_table_clear(LocalMotionTaskTable *table) {
    if (table == NULL || !table->lock_initialized) {
        return;
    }
    pthread_rwlock_wrlock(&table->lock);
    LocalMotionTaskRecord *record = table->owned_head;
    table->owned_head = NULL;
    memset(
        table->by_id,
        0,
        (size_t)table->bucket_count * sizeof(*table->by_id)
    );
    pthread_rwlock_unlock(&table->lock);

    while (record != NULL) {
        LocalMotionTaskRecord *next = record->ownership_next;
        localmotion_task_destroy_record(record);
        record = next;
    }
}

LocalMotionTaskRecord *localmotion_task_table_acquire(
    LocalMotionTaskTable *table,
    uint64_t task_id
) {
    if (table == NULL || !table->lock_initialized) {
        return NULL;
    }
    pthread_rwlock_rdlock(&table->lock);
    LocalMotionTaskRecord *record = localmotion_task_find_unlocked(table, task_id);
    pthread_rwlock_unlock(&table->lock);
    return record;
}
