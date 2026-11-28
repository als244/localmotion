#include "internal.h"

#include <stdlib.h>
#include <string.h>

static uint64_t binding_bucket(
    const LocalMotionPlanObjectTable *table,
    uint64_t plan_object_id
) {
    plan_object_id ^= plan_object_id >> 33U;
    plan_object_id *= UINT64_C(0xff51afd7ed558ccd);
    plan_object_id ^= plan_object_id >> 33U;
    return plan_object_id % table->bucket_count;
}

int localmotion_plan_object_table_initialize(
    LocalMotionPlanObjectTable *table,
    uint64_t bucket_count
) {
    if (table == NULL || bucket_count == 0U ||
        pthread_rwlock_init(&table->lock, NULL) != 0) {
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

void localmotion_plan_object_table_clear(LocalMotionPlanObjectTable *table) {
    if (table == NULL || !table->lock_initialized) {
        return;
    }
    pthread_rwlock_wrlock(&table->lock);
    LocalMotionPlanObjectBinding *binding = table->owned_head;
    table->owned_head = NULL;
    memset(
        table->by_id,
        0,
        (size_t)table->bucket_count * sizeof(*table->by_id)
    );
    pthread_rwlock_unlock(&table->lock);
    while (binding != NULL) {
        LocalMotionPlanObjectBinding *next = binding->ownership_next;
        (void)localmotion_object_owner_release(binding->object);
        free(binding);
        binding = next;
    }
}

void localmotion_plan_object_table_destroy(LocalMotionPlanObjectTable *table) {
    if (table == NULL || !table->lock_initialized) {
        return;
    }
    localmotion_plan_object_table_clear(table);
    free(table->by_id);
    table->by_id = NULL;
    table->owned_head = NULL;
    table->bucket_count = 0U;
    pthread_rwlock_destroy(&table->lock);
    table->lock_initialized = 0U;
}

LocalMotionStatus localmotion_plan_bind_object(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    const LocalMotionObjectHandle *object_handle,
    uint8_t consistency
) {
    if (plan == NULL || plan_object_id == LOCALMOTION_RUNTIME_NO_ID ||
        object_handle == NULL || object_handle->runtime != plan->runtime ||
        object_handle->object == NULL ||
        consistency > LOCALMOTION_OBJECT_UNORDERED ||
        atomic_load_explicit(&plan->closing, memory_order_acquire) != 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionObject *object = object_handle->object;
    if (atomic_load_explicit(&object->detached, memory_order_acquire) != 0U) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionStatus status = localmotion_object_owner_retain(object);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    LocalMotionPlanObjectBinding *created = calloc(1U, sizeof(*created));
    if (created == NULL) {
        (void)localmotion_object_owner_release(object);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    created->plan_object_id = plan_object_id;
    created->object = object;
    created->consistency = consistency;
    LocalMotionPlanObjectTable *table = &plan->object_bindings;
    const uint64_t bucket = binding_bucket(table, plan_object_id);
    pthread_rwlock_wrlock(&table->lock);
    for (LocalMotionPlanObjectBinding *binding = table->by_id[bucket];
         binding != NULL; binding = binding->hash_next) {
        if (binding->plan_object_id != plan_object_id) {
            continue;
        }
        const int matches = binding->object == object &&
            binding->consistency == consistency;
        pthread_rwlock_unlock(&table->lock);
        (void)localmotion_object_owner_release(object);
        free(created);
        return matches
            ? LOCALMOTION_STATUS_OK : LOCALMOTION_STATUS_INVALID_STATE;
    }
    created->hash_next = table->by_id[bucket];
    table->by_id[bucket] = created;
    created->ownership_next = table->owned_head;
    table->owned_head = created;
    pthread_rwlock_unlock(&table->lock);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionObject *localmotion_plan_object_acquire(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    uint8_t *consistency
) {
    if (plan == NULL || !plan->object_bindings_initialized) {
        return NULL;
    }
    LocalMotionPlanObjectTable *table = &plan->object_bindings;
    const uint64_t bucket = binding_bucket(table, plan_object_id);
    pthread_rwlock_rdlock(&table->lock);
    LocalMotionObject *object = NULL;
    for (LocalMotionPlanObjectBinding *binding = table->by_id[bucket];
         binding != NULL; binding = binding->hash_next) {
        if (binding->plan_object_id == plan_object_id) {
            object = binding->object;
            localmotion_object_retain(object);
            if (consistency != NULL) {
                *consistency = binding->consistency;
            }
            break;
        }
    }
    pthread_rwlock_unlock(&table->lock);
    return object;
}
