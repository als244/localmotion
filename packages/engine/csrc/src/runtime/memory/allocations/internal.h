#ifndef LOCALMOTION_ALLOCATIONS_INTERNAL_H
#define LOCALMOTION_ALLOCATIONS_INTERNAL_H

/*
 * What a pool's allocations are, and what happens to one.
 *
 * An allocation is reached through the index, owned through a lease record,
 * created or reused as a lease, and given back through free. One file per
 * stage of that life, in that order. Every function whose name ends in
 * ``_locked`` is called with the pool's lock held and returns with it held.
 */

#include "../../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int localmotion_allocations_stream_equal(
    LocalMotionBackendStream left,
    LocalMotionBackendStream right
);

LocalMotionStatus localmotion_allocations_wait_fixed_reuse_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    const void *pointer,
    LocalMotionBackendStream stream
);

void localmotion_publish_pool_geometry_locked(LocalMotionMemoryPool *pool);

uint64_t localmotion_allocations_mix_index(uint64_t value, uint64_t bucket_count);

void localmotion_allocations_index_allocation_id_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_unindex_allocation_id_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_index_allocation_pointer_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_unindex_allocation_pointer_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_index_reusable_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_unindex_reusable_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_activate_allocation_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *allocation
);

void localmotion_allocations_deactivate_allocation_locked(
    LocalMotionMemoryLease *allocation
);

LocalMotionMemoryLease *localmotion_find_lease(
    LocalMotionMemoryPool *pool,
    uint64_t allocation_id
);

LocalMotionMemoryLease *localmotion_find_lease_by_pointer(
    LocalMotionMemoryPool *pool,
    const void *pointer
);

LocalMotionMemoryLease *localmotion_memory_pool_acquire_lease_record_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionAllocationOrigin origin
);

void localmotion_memory_pool_try_recycle_lease_record_locked(
    LocalMotionMemoryLease *record
);

void localmotion_memory_lease_retain(LocalMotionMemoryLease *lease);

void localmotion_memory_lease_release(LocalMotionMemoryLease *lease);

LocalMotionStatus localmotion_create_fixed_execution_lease_locked(
    LocalMotionPlan *plan,
    const LocalMotionFixedPlacementDescription *placement,
    int plan_owned,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
);

LocalMotionStatus localmotion_create_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    int plan_owned,
    LocalMotionMemoryPlacement placement,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
);

LocalMotionStatus localmotion_allocations_reuse_pending_allocation_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionBackendStream stream,
    LocalMotionAllocationOrigin origin,
    int exact_task_local_only,
    LocalMotionMemoryLease **record
);

int localmotion_allocations_append_lease_use_locked(
    LocalMotionMemoryLease *allocation,
    LocalMotionBackendStream stream
);

LocalMotionStatus localmotion_publish_task_retirement_event(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionBackendStream stream
);

#endif  /* LOCALMOTION_ALLOCATIONS_INTERNAL_H */
