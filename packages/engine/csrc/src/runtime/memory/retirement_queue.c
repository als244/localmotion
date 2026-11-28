#include "../internal.h"

#include <stdlib.h>
#include <string.h>

static int release_event_requirements(
    LocalMotionRuntime *runtime,
    LocalMotionLeaseUseRecord *requirements,
    uint64_t allocation_id
) {
    int status = 0;
    for (LocalMotionLeaseUseRecord *requirement = requirements;
         requirement != NULL; requirement = requirement->next) {
        if (requirement->event == NULL) {
            continue;
        }
        if (localmotion_event_lease_release(
                runtime, requirement->event
            ) != 0) {
            localmotion_latch_failure_locked(
                runtime,
                LOCALMOTION_STATUS_BACKEND_FAILURE,
                LOCALMOTION_FAILURE_REASON_EVENT_RELEASE_REJECTED,
                LOCALMOTION_RUNTIME_NO_ID,
                allocation_id,
                0U
            );
            status = -1;
            continue;
        }
        requirement->event = NULL;
    }
    return status;
}

static void release_retirement_requirements(
    LocalMotionRuntime *runtime,
    LocalMotionRetirementRecord *record
) {
    if (record == NULL) {
        return;
    }
    (void)release_event_requirements(
        runtime,
        record->requirements,
        record->allocation_id
    );
    if (record->requirements != NULL) {
        localmotion_memory_pool_lock_foreground(record->pool);
        const int release_status =
            localmotion_memory_pool_release_use_records_locked(
                record->pool, record->requirements
            );
        localmotion_memory_pool_unlock_foreground(record->pool);
        if (release_status != 0) {
            localmotion_latch_pool_failure_locked(
                runtime,
                record->pool,
                LOCALMOTION_STATUS_INVALID_STATE,
                LOCALMOTION_FAILURE_REASON_USE_RECORD_RETURN_REJECTED,
                LOCALMOTION_RUNTIME_NO_ID,
                record->allocation_id,
                0U
            );
        } else {
            record->requirements = NULL;
        }
    }
    if (localmotion_event_lease_release(
            runtime, record->task_completion_event
        ) != 0) {
        localmotion_latch_failure_locked(
            runtime,
            LOCALMOTION_STATUS_BACKEND_FAILURE,
            LOCALMOTION_FAILURE_REASON_EVENT_RELEASE_REJECTED,
            LOCALMOTION_RUNTIME_NO_ID,
            record->allocation_id,
            0U
        );
    }
    record->task_completion_event = NULL;
}

static void detach_borrowed_requirements_for_teardown(
    LocalMotionRetirementRecord *record
) {
    if (record == NULL || record->allocation == NULL ||
        record->pool == NULL) {
        return;
    }
    LocalMotionMemoryLease *allocation = record->allocation;
    localmotion_memory_pool_lock_foreground(record->pool);
    if (allocation->pool == record->pool &&
        allocation->generation == record->allocation_generation) {
        if (allocation->retirement_requirements == record->requirements) {
            allocation->retirement_requirements = NULL;
        }
        if (allocation->uses == record->requirements) {
            allocation->uses = NULL;
        }
        if (allocation->retirement_event == record->task_completion_event) {
            allocation->retirement_event = NULL;
        }
    }
    localmotion_memory_pool_unlock_foreground(record->pool);
}

static LocalMotionRetirementRecord *acquire_retirement_record(
    LocalMotionRetirementQueue *queue
) {
    pthread_mutex_lock(&queue->lock);
    LocalMotionRetirementRecord *record = queue->free_head;
    const uint8_t sealed = queue->sealed;
    if (record != NULL) {
        queue->free_head = record->free_next;
        record->free_next = NULL;
        --queue->available;
        ++queue->in_use;
        if (queue->in_use > queue->peak_in_use) {
            queue->peak_in_use = queue->in_use;
        }
    } else if (sealed) {
        ++queue->growth_rejections;
    }
    pthread_mutex_unlock(&queue->lock);
    if (record != NULL || sealed) {
        return record;
    }
    return calloc(1U, sizeof(*record));
}

static void release_retirement_record(
    LocalMotionRetirementQueue *queue,
    LocalMotionRetirementRecord *record
) {
    if (!record->pool_owned) {
        free(record);
        return;
    }
    memset(record, 0, sizeof(*record));
    record->pool_owned = 1U;
    pthread_mutex_lock(&queue->lock);
    record->free_next = queue->free_head;
    queue->free_head = record;
    ++queue->available;
    if (queue->in_use != 0U) {
        --queue->in_use;
    }
    pthread_mutex_unlock(&queue->lock);
}

static void destroy_retirement_record(
    LocalMotionRuntime *runtime,
    LocalMotionRetirementRecord *record
) {
    if (record == NULL) {
        return;
    }
    LocalMotionMemoryLease *allocation = record->allocation;
    LocalMotionPlan *plan_owner = record->plan_owner;
    record->allocation = NULL;
    record->plan_owner = NULL;
    release_retirement_requirements(runtime, record);
    release_retirement_record(&runtime->retirements, record);
    localmotion_memory_lease_release(allocation);
    if (plan_owner != NULL) {
        (void)atomic_fetch_sub_explicit(
            &plan_owner->pending_retirements, 1U, memory_order_release
        );
    }
}

int localmotion_retirement_queue_initialize(
    LocalMotionRetirementQueue *queue
) {
    if (queue == NULL) {
        return -1;
    }
    *queue = (LocalMotionRetirementQueue){0};
    if (pthread_mutex_init(&queue->lock, NULL) != 0) {
        return -1;
    }
    queue->lock_initialized = 1U;
    atomic_init(&queue->count, 0U);
    return 0;
}

LocalMotionStatus localmotion_retirement_queue_reserve(
    LocalMotionRetirementQueue *queue,
    uint64_t minimum_free_records
) {
    if (queue == NULL || !queue->lock_initialized ||
        minimum_free_records == 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&queue->lock);
    if (queue->available >= minimum_free_records) {
        queue->sealed = 1U;
        pthread_mutex_unlock(&queue->lock);
        return LOCALMOTION_STATUS_OK;
    }
    const uint64_t additional = minimum_free_records - queue->available;
    pthread_mutex_unlock(&queue->lock);

    if (additional > SIZE_MAX / sizeof(LocalMotionRetirementRecord)) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    LocalMotionRetirementRecordBlock *block = calloc(1U, sizeof(*block));
    LocalMotionRetirementRecord *records = calloc(
        (size_t)additional, sizeof(*records)
    );
    if (block == NULL || records == NULL) {
        free(records);
        free(block);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    block->records = records;
    block->count = additional;

    pthread_mutex_lock(&queue->lock);
    block->next = queue->blocks;
    queue->blocks = block;
    for (uint64_t index = 0U; index < additional; ++index) {
        records[index].pool_owned = 1U;
        records[index].free_next = queue->free_head;
        queue->free_head = &records[index];
    }
    queue->capacity += additional;
    queue->available += additional;
    queue->sealed = 1U;
    pthread_mutex_unlock(&queue->lock);
    return LOCALMOTION_STATUS_OK;
}

void localmotion_retirement_queue_destroy(
    LocalMotionRuntime *runtime,
    LocalMotionRetirementQueue *queue
) {
    if (runtime == NULL || queue == NULL || !queue->lock_initialized) {
        return;
    }
    LocalMotionRetirementRecord *record = queue->head;
    while (record != NULL) {
        LocalMotionRetirementRecord *next = record->next;
        LocalMotionMemoryLease *allocation = record->allocation;
        LocalMotionPlan *plan_owner = record->plan_owner;
        detach_borrowed_requirements_for_teardown(record);
        record->allocation = NULL;
        record->plan_owner = NULL;
        release_retirement_requirements(runtime, record);
        localmotion_memory_lease_release(allocation);
        if (plan_owner != NULL) {
            (void)atomic_fetch_sub_explicit(
                &plan_owner->pending_retirements, 1U, memory_order_release
            );
        }
        if (!record->pool_owned) {
            free(record);
        }
        record = next;
    }
    LocalMotionRetirementRecordBlock *block = queue->blocks;
    while (block != NULL) {
        LocalMotionRetirementRecordBlock *next = block->next;
        free(block->records);
        free(block);
        block = next;
    }
    queue->head = NULL;
    queue->tail = NULL;
    atomic_store_explicit(&queue->count, 0U, memory_order_release);
    pthread_mutex_destroy(&queue->lock);
    queue->lock_initialized = 0U;
}

LocalMotionStatus localmotion_retirement_enqueue_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *allocation
) {
    if (runtime == NULL || allocation == NULL ||
        !allocation->logical_freed || allocation->pointer == NULL ||
        (allocation->retirement_requirements == NULL &&
         allocation->retirement_event == NULL)) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (allocation->retirement_enqueued_generation == allocation->generation) {
        return LOCALMOTION_STATUS_OK;
    }

    LocalMotionRetirementRecord *record = acquire_retirement_record(
        &runtime->retirements
    );
    if (record == NULL) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    record->allocation = allocation;
    record->plan_owner = localmotion_current_plan(runtime);
    localmotion_memory_lease_retain(allocation);
    record->pool = allocation->pool;
    record->allocation_id = allocation->allocation_id;
    record->allocation_generation = allocation->generation;
    record->requirements = allocation->retirement_requirements;
    record->task_completion_event = allocation->retirement_event;
    allocation->retirement_enqueued_generation = allocation->generation;
    if (record->plan_owner != NULL) {
        (void)atomic_fetch_add_explicit(
            &record->plan_owner->pending_retirements,
            1U,
            memory_order_release
        );
    }

    LocalMotionRetirementQueue *queue = &runtime->retirements;
    pthread_mutex_lock(&queue->lock);
    if (queue->tail == NULL) {
        queue->head = record;
    } else {
        queue->tail->next = record;
    }
    queue->tail = record;
    (void)atomic_fetch_add_explicit(
        &queue->count, 1U, memory_order_release
    );
    pthread_mutex_unlock(&queue->lock);
    return LOCALMOTION_STATUS_OK;
}

static int retirement_complete(const LocalMotionRetirementRecord *record) {
    if (record->task_completion_event != NULL &&
        !localmotion_event_lease_is_complete(record->task_completion_event)) {
        return 0;
    }
    for (const LocalMotionLeaseUseRecord *requirement = record->requirements;
         requirement != NULL; requirement = requirement->next) {
        if (requirement->event != NULL && atomic_load_explicit(
                &requirement->event->backend_complete,
                memory_order_acquire
            ) == 0U) {
            return 0;
        }
    }
    return 1;
}

static void append_retry(
    LocalMotionRetirementRecord **head,
    LocalMotionRetirementRecord **tail,
    LocalMotionRetirementRecord *record
) {
    record->next = NULL;
    if (*tail == NULL) {
        *head = record;
    } else {
        (*tail)->next = record;
    }
    *tail = record;
}

LocalMotionRetirementWork localmotion_handle_retirements(
    LocalMotionRuntime *runtime
) {
    LocalMotionRetirementWork work = {0};
    if (runtime == NULL) {
        return work;
    }
    LocalMotionRetirementQueue *queue = &runtime->retirements;
    pthread_mutex_lock(&queue->lock);
    LocalMotionRetirementRecord *record = queue->head;
    queue->head = NULL;
    queue->tail = NULL;
    pthread_mutex_unlock(&queue->lock);

    LocalMotionRetirementRecord *retry_head = NULL;
    LocalMotionRetirementRecord *retry_tail = NULL;
    while (record != NULL) {
        LocalMotionRetirementRecord *next = record->next;
        const int complete = retirement_complete(record);
        if (!complete) {
            append_retry(&retry_head, &retry_tail, record);
            record = next;
            continue;
        }

        /*
         * Completion discovery never owns the memory pool.  Background
         * reclamation enters only through the pool's generic priority-aware
         * interface, which declines ownership while a foreground allocator
         * client is waiting.  Requeue the remaining completed records and let
         * the foreground call run before another background attempt.
         */
        LocalMotionMemoryPool *pool = record->pool;
        if (!localmotion_memory_pool_try_lock_reclamation(pool)) {
            work.pool_busy = 1U;
            append_retry(&retry_head, &retry_tail, record);
            while (next != NULL) {
                LocalMotionRetirementRecord *remaining = next->next;
                append_retry(&retry_head, &retry_tail, next);
                next = remaining;
            }
            break;
        }
        int released = 0;
        LocalMotionMemoryLease *allocation = record->allocation;
        if (allocation->pool == pool &&
            allocation->generation == record->allocation_generation &&
            allocation->logical_freed && allocation->pointer != NULL &&
            allocation->retirement_enqueued_generation ==
                record->allocation_generation) {
            if (allocation->uses == record->requirements) {
                allocation->uses = NULL;
            }
            allocation->retirement_requirements = NULL;
            allocation->retirement_event = NULL;
            localmotion_append_trace_event_locked(
                runtime,
                LOCALMOTION_TRACE_RETIREMENT_COMPLETED,
                allocation->release_task_id,
                LOCALMOTION_RUNTIME_NO_ID,
                allocation->allocation_id,
                allocation->requested_bytes,
                allocation->offset,
                allocation->charged_bytes
            );
            localmotion_release_lease_locked(runtime, allocation);
            released = 1;
        }
        if (allocation->pool == pool &&
            allocation->generation == record->allocation_generation) {
            if (allocation->retirement_requirements ==
                record->requirements) {
                allocation->retirement_requirements = NULL;
            }
            if (allocation->uses == record->requirements) {
                allocation->uses = NULL;
            }
            if (allocation->retirement_event ==
                record->task_completion_event) {
                allocation->retirement_event = NULL;
            }
        }
        /* Keep the queue-owned events alive until the lease is detached under
         * the pool lock: a fixed-slot allocator may still need to enqueue a
         * wait on them. destroy_retirement_record releases the events and use
         * records after unlocking, without racing that foreground reader. */
        localmotion_memory_pool_unlock_reclamation(pool);

        if (released && atomic_fetch_sub_explicit(
                &runtime->pending_retirements, 1U, memory_order_release
            ) == 1U) {
            localmotion_idle_notify(runtime);
        }
        if (released) {
            (void)atomic_fetch_sub_explicit(
                &pool->pending_retirements, 1U, memory_order_release
            );
        }
        destroy_retirement_record(runtime, record);
        (void)atomic_fetch_sub_explicit(
            &queue->count, 1U, memory_order_release
        );
        record = next;
    }

    if (retry_head != NULL) {
        pthread_mutex_lock(&queue->lock);
        if (queue->tail == NULL) {
            queue->head = retry_head;
        } else {
            queue->tail->next = retry_head;
        }
        queue->tail = retry_tail;
        pthread_mutex_unlock(&queue->lock);
    }
    return work;
}

int localmotion_has_actionable_retirement(LocalMotionRuntime *runtime) {
    return runtime != NULL && atomic_load_explicit(
        &runtime->retirements.count, memory_order_acquire
    ) != 0U;
}
