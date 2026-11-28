/* Creating one lease over pool memory, and releasing it. */
#include "internal.h"

static void publish_lease_record_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *record,
    LocalMotionAllocationCategory category
) {
    LocalMotionMemoryPool *pool = record->pool;
    localmotion_allocations_activate_allocation_locked(pool, record);
    localmotion_allocations_index_allocation_id_locked(pool, record);
    localmotion_allocations_index_allocation_pointer_locked(pool, record);
    pool->requested_allocated_bytes += record->requested_bytes;
    if (pool->requested_allocated_bytes >
        pool->peak_requested_allocated_bytes) {
        pool->peak_requested_allocated_bytes =
            pool->requested_allocated_bytes;
    }
    ++pool->live_allocations;
    localmotion_append_allocation_event_locked(
        runtime, record, LOCALMOTION_ALLOCATION_CREATED, category
    );
}

static LocalMotionStatus own_and_publish_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *created,
    int plan_owned,
    LocalMotionMemoryLease **record
) {
    LocalMotionMemoryPool *pool = created->pool;
    created->plan_owned = plan_owned;
    publish_lease_record_locked(
        runtime,
        created,
        plan_owned ? LOCALMOTION_ALLOCATION_PLANNED_OBJECT
                   : LOCALMOTION_ALLOCATION_ANONYMOUS
    );
    const LocalMotionStatus status = localmotion_failure_status(runtime);
    if (status == LOCALMOTION_STATUS_OK) {
        *record = created;
        return status;
    }
    localmotion_allocations_unindex_allocation_pointer_locked(pool, created);
    localmotion_allocations_unindex_allocation_id_locked(pool, created);
    localmotion_allocations_deactivate_allocation_locked(created);
    pool->requested_allocated_bytes -= created->requested_bytes;
    --pool->live_allocations;
    (void)localmotion_memory_pool_release_lease_locked(created);
    localmotion_publish_pool_geometry_locked(pool);
    localmotion_memory_pool_try_recycle_lease_record_locked(created);
    return status;
}

static LocalMotionStatus create_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    int plan_owned,
    LocalMotionMemoryPlacement placement,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
) {
    if (record == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *record = NULL;
    if (pool == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (alignment < pool->minimum_alignment) {
        alignment = pool->minimum_alignment;
    }
    LocalMotionMemoryLease *created =
        localmotion_memory_pool_acquire_lease_record_locked(
        runtime, pool, origin
    );
    if (created == NULL) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    const int reserve_status = localmotion_memory_pool_reserve_lease_locked(
        pool,
        created,
        bytes,
        alignment,
        placement
    );
    if (reserve_status != 0) {
        localmotion_memory_pool_try_recycle_lease_record_locked(created);
        return reserve_status > 0
            ? LOCALMOTION_STATUS_OUT_OF_MEMORY
            : LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    localmotion_publish_pool_geometry_locked(pool);
    return own_and_publish_lease_locked(
        runtime, created, plan_owned, record
    );
}

LocalMotionStatus localmotion_create_fixed_execution_lease_locked(
    LocalMotionPlan *plan,
    const LocalMotionFixedPlacementDescription *placement,
    int plan_owned,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
) {
    if (plan == NULL || placement == NULL || record == NULL ||
        (placement->kind != LOCALMOTION_FIXED_TASK_ALLOCATION &&
         placement->kind != LOCALMOTION_FIXED_ACTION_DESTINATION)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionRuntime *runtime = plan->runtime;
    *record = NULL;
    LocalMotionMemoryPool *pool = plan->execution_pool;
    LocalMotionMemoryLease *created =
        localmotion_memory_pool_acquire_lease_record_locked(
        runtime, pool, origin
    );
    if (created == NULL) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    LocalMotionStatus status =
        localmotion_fixed_layout_adopt_execution_lease_locked(
            plan,
            created,
            placement->offset,
            placement->bytes,
            placement->alignment_bytes
        );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_memory_pool_try_recycle_lease_record_locked(created);
        return status;
    }
    return own_and_publish_lease_locked(
        runtime, created, plan_owned, record
    );
}

LocalMotionStatus localmotion_create_successor_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
) {
    if (runtime == NULL || pool == NULL || record == NULL || bytes == 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *record = NULL;
    LocalMotionMemoryLease *created =
        localmotion_memory_pool_acquire_lease_record_locked(
        runtime, pool, origin
    );
    if (created == NULL) {
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    const int reserve_status =
        localmotion_memory_pool_reserve_causal_successor_locked(
            pool,
            created,
            bytes,
            alignment
        );
    if (reserve_status != 0) {
        localmotion_memory_pool_try_recycle_lease_record_locked(created);
        return reserve_status > 0
            ? LOCALMOTION_STATUS_OUT_OF_MEMORY
            : LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    /* The predecessor is now promised to this transfer reservation. */
    localmotion_allocations_unindex_reusable_locked(pool, created->causal_predecessor);
    created->plan_owned = 1;
    created->ever_plan_owned = 1;
    *record = created;
    return LOCALMOTION_STATUS_OK;
}

static void publish_successor_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *successor
) {
    if (successor->active_previous_link != NULL) {
        return;
    }
    publish_lease_record_locked(
        runtime,
        successor,
        LOCALMOTION_ALLOCATION_PLANNED_OBJECT
    );
    localmotion_publish_pool_geometry_locked(successor->pool);
}

int localmotion_acquire_reserved_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *successor,
    LocalMotionEventLease **dependency_event
) {
    const int status = localmotion_memory_pool_acquire_reserved_lease_locked(
        successor, dependency_event
    );
    if (status == 0) {
        publish_successor_lease_locked(runtime, successor);
    }
    return status;
}

void localmotion_cancel_reservation_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *lease
) {
    if (runtime == NULL || lease == NULL) {
        return;
    }
    if (lease->state == LOCALMOTION_LEASE_SUCCESSOR_RESERVED) {
        LocalMotionMemoryLease *predecessor = lease->causal_predecessor;
        if (localmotion_memory_pool_cancel_reservation_locked(lease) != 0) {
            localmotion_latch_failure_locked(
                runtime,
                LOCALMOTION_STATUS_INTERNAL_FAILURE,
                LOCALMOTION_FAILURE_REASON_RESERVATION_CANCEL_REJECTED,
                LOCALMOTION_RUNTIME_NO_ID,
                lease->allocation_id,
                lease->requested_bytes
            );
        } else if (predecessor != NULL && predecessor->logical_freed &&
                   predecessor->pointer != NULL &&
                   !predecessor->retirement_preparing) {
            localmotion_allocations_index_reusable_locked(
                predecessor->pool, predecessor
            );
        }
        if (lease->state == LOCALMOTION_LEASE_FREE) {
            lease->plan_owned = 0;
            lease->framework_free_seen = 1;
            localmotion_memory_pool_try_recycle_lease_record_locked(lease);
        }
        return;
    }
    localmotion_release_lease_locked(runtime, lease);
}

LocalMotionStatus localmotion_create_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    int plan_owned,
    LocalMotionMemoryPlacement placement,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
) {
    return create_lease_locked(
        runtime,
        pool,
        bytes,
        alignment,
        plan_owned,
        placement,
        origin,
        record
    );
}

void localmotion_release_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *allocation
) {
    if (allocation->pointer == NULL) {
        return;
    }
    LocalMotionMemoryLease *causal_successor = allocation->causal_successor;
    LocalMotionMemoryPool *pool = allocation->pool;
    localmotion_allocations_unindex_reusable_locked(pool, allocation);
    localmotion_append_allocation_event_locked(
        runtime,
        allocation,
        LOCALMOTION_ALLOCATION_RELEASED,
        allocation->plan_owned ? LOCALMOTION_ALLOCATION_PLANNED_OBJECT
                               : LOCALMOTION_ALLOCATION_ANONYMOUS
    );
    const uint64_t requested_bytes = allocation->requested_bytes;
    const uint64_t charged_bytes = allocation->charged_bytes;
    const int retain_framework_lookup = allocation->ever_plan_owned &&
        !allocation->framework_free_seen;
    if (!retain_framework_lookup) {
        localmotion_allocations_unindex_allocation_pointer_locked(pool, allocation);
        localmotion_allocations_unindex_allocation_id_locked(pool, allocation);
    }
    if (localmotion_memory_pool_release_lease_locked(allocation) != 0) {
        localmotion_latch_failure_locked(
            runtime,
            LOCALMOTION_STATUS_INTERNAL_FAILURE,
            LOCALMOTION_FAILURE_REASON_LEASE_RELEASE_REJECTED,
            LOCALMOTION_RUNTIME_NO_ID,
            allocation->allocation_id,
            charged_bytes
        );
        return;
    }
    if (localmotion_memory_pool_release_use_records_locked(
            pool, allocation->uses
        ) != 0) {
        localmotion_latch_failure_locked(
            runtime,
            LOCALMOTION_STATUS_INVALID_STATE,
            LOCALMOTION_FAILURE_REASON_USE_RECORD_RETURN_REJECTED,
            LOCALMOTION_RUNTIME_NO_ID,
            allocation->allocation_id,
            0U
        );
        return;
    }
    allocation->uses = NULL;
    localmotion_publish_pool_geometry_locked(pool);
    localmotion_allocations_deactivate_allocation_locked(allocation);
    allocation->logical_freed = 1;
    allocation->plan_owned = 0;
    allocation->bound_object = NULL;
    pool->requested_allocated_bytes -= requested_bytes;
    if (pool->live_allocations != 0U) {
        --pool->live_allocations;
    }
    if (causal_successor != NULL &&
        causal_successor->state == LOCALMOTION_LEASE_RESERVED) {
        publish_successor_lease_locked(runtime, causal_successor);
    }
    localmotion_memory_pool_try_recycle_lease_record_locked(allocation);
}
