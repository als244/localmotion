/* The release frontier: reserve, adopt, retire, release. */
#include "internal.h"

int localmotion_memory_pool_reserve_locked(
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionMemoryPlacement placement,
    uint64_t *offset
) {
    if (pool == NULL || !pool->initialized || offset == NULL || bytes == 0U) {
        return -1;
    }
    if (alignment < pool->minimum_alignment) {
        alignment = pool->minimum_alignment;
    }
    switch (placement) {
        case LOCALMOTION_MEMORY_FIRST_FIT:
            return localmotion_range_allocate(
                &pool->ranges, bytes, alignment, offset
            );
        case LOCALMOTION_MEMORY_BEST_FIT_LOW:
            return localmotion_range_allocate_best_fit_low(
                &pool->ranges, bytes, alignment, offset
            );
        case LOCALMOTION_MEMORY_BEST_FIT_HIGH:
            return localmotion_range_allocate_best_fit_high(
                &pool->ranges, bytes, alignment, offset
            );
    }
    return -1;
}

int localmotion_memory_pool_release_locked(
    LocalMotionMemoryPool *pool,
    uint64_t offset,
    uint64_t bytes
) {
    if (pool == NULL || !pool->initialized) {
        return -1;
    }
    const int status = localmotion_range_free(&pool->ranges, offset, bytes);
    if (status == 0) {
        (void)atomic_fetch_add_explicit(
            &pool->capacity_epoch, 1U, memory_order_release
        );
    }
    return status;
}

int localmotion_memory_pool_reserve_at_locked(
    LocalMotionMemoryPool *pool,
    uint64_t offset,
    uint64_t bytes
) {
    if (pool == NULL || !pool->initialized || bytes == 0U) {
        return -1;
    }
    return localmotion_range_allocate_at(&pool->ranges, offset, bytes);
}

int localmotion_memory_pool_reserve_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionMemoryPlacement placement
) {
    if (pool == NULL || lease == NULL || lease->state != LOCALMOTION_LEASE_FREE) {
        return -1;
    }
    const uint64_t charged = bytes == 0U ? 1U : bytes;
    if (alignment < pool->minimum_alignment) {
        alignment = pool->minimum_alignment;
    }
    uint64_t offset = 0U;
    const int status = localmotion_memory_pool_reserve_locked(
        pool, charged, alignment, placement, &offset
    );
    if (status != 0) {
        return status;
    }
    const int adopt_status = localmotion_memory_pool_adopt_lease_locked(
        pool, lease, bytes, alignment, offset
    );
    if (adopt_status != 0) {
        (void)localmotion_memory_pool_release_locked(pool, offset, charged);
    }
    return adopt_status;
}

static int adopt_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t offset,
    uint8_t owns_pool_range
) {
    const uint64_t charged = bytes == 0U ? 1U : bytes;
    if (pool == NULL || lease == NULL || alignment == 0U ||
        lease->pool != NULL ||
        lease->pool_next != NULL || lease->pool_previous_link != NULL ||
        offset > pool->ranges.capacity ||
        charged > pool->ranges.capacity - offset) {
        return -1;
    }
    lease->pool = pool;
    lease->state = LOCALMOTION_LEASE_IN_USE;
    lease->requested_bytes = bytes;
    lease->charged_bytes = charged;
    lease->alignment_bytes = alignment;
    lease->offset = offset;
    lease->request_sequence = pool->next_request_sequence++;
    lease->pointer = localmotion_memory_pool_pointer(pool, offset);
    lease->retired_pointer = NULL;
    lease->causal_predecessor = NULL;
    lease->causal_successor = NULL;
    lease->causal_predecessor_generation = 0U;
    lease->causal_event = NULL;
    lease->causal_dependency_expected = 0U;
    lease->owns_pool_range = owns_pool_range;
    lease->pool_next = pool->range_leases;
    lease->pool_previous_link = &pool->range_leases;
    if (lease->pool_next != NULL) {
        lease->pool_next->pool_previous_link = &lease->pool_next;
    }
    pool->range_leases = lease;
    return 0;
}

int localmotion_memory_pool_adopt_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t offset
) {
    return adopt_lease_locked(pool, lease, bytes, alignment, offset, 1U);
}

int localmotion_memory_pool_adopt_borrowed_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t offset
) {
    return adopt_lease_locked(pool, lease, bytes, alignment, offset, 0U);
}

int localmotion_memory_pool_mark_reserved_locked(
    LocalMotionMemoryLease *lease
) {
    if (lease == NULL || lease->pool == NULL ||
        lease->state != LOCALMOTION_LEASE_IN_USE) {
        return -1;
    }
    lease->state = LOCALMOTION_LEASE_RESERVED;
    lease->pool->reserved_bytes += lease->charged_bytes;
    return 0;
}

int localmotion_memory_pool_begin_retirement_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease *dependency_event,
    int dependency_expected
) {
    if (lease == NULL || lease->pool == NULL ||
        lease->state != LOCALMOTION_LEASE_IN_USE ||
        lease->causal_successor != NULL ||
        (dependency_event != NULL && dependency_expected != 0)) {
        return -1;
    }
    lease->state = LOCALMOTION_LEASE_RETIRE_PENDING;
    lease->release_sequence = lease->pool->next_release_sequence++;
    lease->causal_event = dependency_event;
    lease->causal_dependency_expected = dependency_expected != 0 ? 1U : 0U;
    return 0;
}

int localmotion_memory_pool_publish_retirement_dependency_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease *dependency_event
) {
    if (lease == NULL || dependency_event == NULL || lease->pool == NULL ||
        lease->state != LOCALMOTION_LEASE_RETIRE_PENDING ||
        lease->causal_event != NULL ||
        lease->causal_dependency_expected == 0U) {
        return -1;
    }
    lease->causal_event = dependency_event;
    lease->causal_dependency_expected = 0U;
    return 0;
}

int localmotion_memory_pool_cancel_retirement_locked(
    LocalMotionMemoryLease *lease
) {
    if (lease == NULL || lease->pool == NULL ||
        lease->state != LOCALMOTION_LEASE_RETIRE_PENDING ||
        lease->causal_successor != NULL) {
        return -1;
    }
    lease->state = LOCALMOTION_LEASE_IN_USE;
    lease->causal_event = NULL;
    lease->causal_dependency_expected = 0U;
    return 0;
}

int localmotion_memory_pool_acquire_reserved_lease_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease **dependency_event
) {
    if (dependency_event == NULL) {
        return -1;
    }
    *dependency_event = NULL;
    if (lease == NULL || lease->pool == NULL) {
        return -1;
    }
    if (lease->state == LOCALMOTION_LEASE_SUCCESSOR_RESERVED) {
        return localmotion_pool_handoff_causal_range_locked(
            lease, LOCALMOTION_LEASE_IN_USE, dependency_event
        );
    }
    if (lease->state != LOCALMOTION_LEASE_RESERVED ||
        lease->pool->reserved_bytes < lease->charged_bytes) {
        return -1;
    }
    lease->pool->reserved_bytes -= lease->charged_bytes;
    lease->state = LOCALMOTION_LEASE_IN_USE;
    return 0;
}

int localmotion_memory_pool_cancel_reservation_locked(
    LocalMotionMemoryLease *lease
) {
    if (lease == NULL || lease->pool == NULL) {
        return -1;
    }
    if (lease->state != LOCALMOTION_LEASE_SUCCESSOR_RESERVED) {
        return localmotion_memory_pool_release_lease_locked(lease);
    }
    LocalMotionMemoryPool *pool = lease->pool;
    LocalMotionMemoryLease *predecessor = lease->causal_predecessor;
    if (predecessor == NULL || predecessor->causal_successor != lease ||
        predecessor->generation != lease->causal_predecessor_generation ||
        pool->reserved_bytes < lease->charged_bytes) {
        return -1;
    }
    predecessor->causal_successor = NULL;
    lease->causal_predecessor = NULL;
    lease->causal_predecessor_generation = 0U;
    pool->reserved_bytes -= lease->charged_bytes;
    lease->pool = NULL;
    lease->state = LOCALMOTION_LEASE_FREE;
    lease->requested_bytes = 0U;
    lease->charged_bytes = 0U;
    lease->alignment_bytes = 0U;
    lease->offset = 0U;
    lease->pointer = NULL;
    lease->causal_event = NULL;
    lease->causal_dependency_expected = 0U;
    lease->owns_pool_range = 0U;
    return 0;
}

int localmotion_memory_pool_release_lease_locked(
    LocalMotionMemoryLease *lease
) {
    if (lease != NULL &&
        lease->state == LOCALMOTION_LEASE_PREDECESSOR_TRANSFERRED &&
        lease->pool == NULL) {
        lease->state = LOCALMOTION_LEASE_FREE;
        lease->pointer = NULL;
        lease->requested_bytes = 0U;
        lease->charged_bytes = 0U;
        lease->alignment_bytes = 0U;
        lease->offset = 0U;
        lease->causal_event = NULL;
        lease->causal_dependency_expected = 0U;
        lease->owns_pool_range = 0U;
        return 0;
    }
    if (lease == NULL || lease->pool == NULL ||
        lease->state == LOCALMOTION_LEASE_FREE ||
        lease->pool_previous_link == NULL ||
        *lease->pool_previous_link != lease) {
        return -1;
    }
    if (lease->extra_spill_owners != 0U) {
        --lease->extra_spill_owners;
        return 0;
    }
    LocalMotionMemoryPool *pool = lease->pool;
    if (lease->causal_successor != NULL) {
        LocalMotionMemoryLease *successor = lease->causal_successor;
        const int handoff_status = localmotion_pool_handoff_causal_range_locked(
            successor,
            LOCALMOTION_LEASE_RESERVED,
            NULL
        );
        if (handoff_status != 0) {
            return handoff_status;
        }
        lease->state = LOCALMOTION_LEASE_FREE;
        lease->pointer = NULL;
        lease->requested_bytes = 0U;
        lease->charged_bytes = 0U;
        lease->alignment_bytes = 0U;
        lease->offset = 0U;
        lease->causal_event = NULL;
        lease->causal_dependency_expected = 0U;
        lease->owns_pool_range = 0U;
        return 0;
    }
    if (lease->state == LOCALMOTION_LEASE_SUCCESSOR_RESERVED ||
        lease->state == LOCALMOTION_LEASE_PREDECESSOR_TRANSFERRED) {
        return -1;
    }
    if (lease->state == LOCALMOTION_LEASE_RESERVED) {
        if (pool->reserved_bytes < lease->charged_bytes) {
            return -1;
        }
        pool->reserved_bytes -= lease->charged_bytes;
    }
    lease->release_sequence = pool->next_release_sequence++;
    const int status = lease->owns_pool_range
        ? localmotion_memory_pool_release_locked(
              pool, lease->offset, lease->charged_bytes
          )
        : 0;
    if (status == 0) {
        lease->retired_pointer = lease->pointer;
        *lease->pool_previous_link = lease->pool_next;
        if (lease->pool_next != NULL) {
            lease->pool_next->pool_previous_link = lease->pool_previous_link;
        }
        lease->pool_next = NULL;
        lease->pool_previous_link = NULL;
        lease->pool = NULL;
        lease->state = LOCALMOTION_LEASE_FREE;
        lease->requested_bytes = 0U;
        lease->charged_bytes = 0U;
        lease->alignment_bytes = 0U;
        lease->offset = 0U;
        lease->pointer = NULL;
        lease->causal_event = NULL;
        lease->causal_dependency_expected = 0U;
        lease->owns_pool_range = 0U;
    }
    return status;
}
