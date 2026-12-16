#ifndef LOCALMOTION_RUNTIME_MEMORY_INTERNAL_H
#define LOCALMOTION_RUNTIME_MEMORY_INTERNAL_H

/*
 * Ranges, pools, leases and retirement.
 *
 * A pool owns one bounded region and the leases suballocated from it. A lease
 * outlives its physical range: the range returns to the allocator once the
 * work that touched it completes, while the metadata record stays with the
 * pool for reuse.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

#include "../sync/internal.h"

typedef struct LocalMotionRange {
    uint64_t offset;
    uint64_t bytes;
    struct LocalMotionRange *next;
} LocalMotionRange;

typedef struct LocalMotionRangeAllocator {
    uint64_t capacity;
    uint64_t allocated;
    uint64_t peak_allocated;
    LocalMotionRange *free_ranges;
    /*
     * Production pools leave these fields null and allocate range nodes from
     * the process heap. Admission workspaces supply a bounded borrowed arena
     * so repeated candidate evaluation executes the identical range policy
     * without per-operation heap traffic.
     */
    LocalMotionRange *node_storage;
    uint64_t node_capacity;
    LocalMotionRange *available_nodes;
} LocalMotionRangeAllocator;

typedef struct LocalMotionObject LocalMotionObject;

/*
 * One reusable record follows a lease use from stream attribution through
 * retirement completion.  The record is never copied: while the lease is
 * live, ``event`` is null; an ordinary asynchronous free fills the event in
 * place and transfers ownership of the complete list to the retirement queue.
 */
typedef struct LocalMotionLeaseUseRecord {
    LocalMotionBackendStream stream;
    LocalMotionEventLease *event;
    struct LocalMotionLeaseUseRecord *next;
    struct LocalMotionLeaseUseRecord *ownership_next;
    struct LocalMotionLeaseUseRecord *free_next;
} LocalMotionLeaseUseRecord;

typedef enum LocalMotionMemoryPlacement {
    LOCALMOTION_MEMORY_FIRST_FIT = 0,
    LOCALMOTION_MEMORY_BEST_FIT_LOW = 1,
    LOCALMOTION_MEMORY_BEST_FIT_HIGH = 2,
} LocalMotionMemoryPlacement;

/*
 * Owns one bounded region and its suballocation geometry. A device pool's
 * memory is backend memory; a pinned-host pool's is host memory the pool
 * allocates and the backend registers.
 */
typedef struct LocalMotionMemoryPool {
    pthread_mutex_t lock;
    _Atomic uint64_t foreground_waiters;
    _Atomic uint64_t reservation_waiters;
    _Atomic uint64_t capacity_epoch;
    LocalMotionRangeAllocator ranges;
    /* Physical range owners currently registered with the range allocator. */
    struct LocalMotionMemoryLease *range_leases;
    /* Complete lease metadata owned by this pool until runtime teardown. */
    struct LocalMotionMemoryLease *owned_leases;
    /* Reusable metadata records; these own no physical range while linked. */
    struct LocalMotionMemoryLease *free_lease_records;
    /* Reusable stream-use and retirement-requirement records. */
    LocalMotionLeaseUseRecord *owned_use_records;
    LocalMotionLeaseUseRecord *free_use_records;
    struct LocalMotionMemoryLease *active_leases;
    struct LocalMotionMemoryLease **leases_by_id;
    struct LocalMotionMemoryLease **leases_by_pointer;
    struct LocalMotionMemoryLease **reusable_leases_by_size;
    /* Cold-reserved workspace for prospective causal-release queries. */
    struct LocalMotionMemoryLease **release_frontier_workspace;
    LocalMotionRange *release_range_workspace;
    /* How this pool's memory was obtained, and whatever that kind needs kept
       in order to give it back. The pool never looks inside the state. */
    LocalMotionPoolMemoryDescription memory;
    void *memory_state;
    uint8_t kind;
    void *base;
    /* The mapping's length, what its release must unmap. */
    uint64_t memory_bytes;
    uint32_t pool_id;
    uint64_t minimum_alignment;
    uint64_t next_request_sequence;
    uint64_t next_release_sequence;
    uint64_t reserved_bytes;
    uint64_t allocation_index_bucket_count;
    uint64_t reusable_index_bucket_count;
    uint64_t release_frontier_capacity;
    uint64_t release_range_capacity;
    uint64_t requested_allocated_bytes;
    uint64_t peak_requested_allocated_bytes;
    uint64_t live_allocations;
    uint64_t blocked_allocators;
    uint64_t lease_record_capacity;
    uint64_t lease_record_available;
    uint64_t lease_record_in_use;
    uint64_t lease_record_peak_in_use;
    uint64_t lease_record_growth_rejections;
    uint64_t use_record_capacity;
    uint64_t use_record_available;
    uint64_t use_record_in_use;
    uint64_t use_record_peak_in_use;
    uint64_t use_record_growth_rejections;
    /* Plans' slices lent back to this pool for planning; while any is, no
       slice is reserved here, so each can be taken back where it was. */
    uint32_t lent_slices;
    _Atomic uint64_t pending_retirements;
    _Atomic uint64_t pending_capacity_actions;
    _Atomic uint64_t free_bytes_snapshot;
    _Atomic uint64_t largest_free_bytes_snapshot;
    uint8_t initialized;
} LocalMotionMemoryPool;

typedef enum LocalMotionMemoryLeaseState {
    LOCALMOTION_LEASE_FREE = 0,
    LOCALMOTION_LEASE_IN_USE = 1,
    LOCALMOTION_LEASE_RETIRE_PENDING = 2,
    LOCALMOTION_LEASE_RESERVED = 3,
    LOCALMOTION_LEASE_SUCCESSOR_RESERVED = 4,
    LOCALMOTION_LEASE_PREDECESSOR_TRANSFERRED = 5,
} LocalMotionMemoryLeaseState;

typedef struct LocalMotionMemoryLease {
    /* Stable metadata owner; unlike ``pool``, this survives physical release. */
    LocalMotionMemoryPool *metadata_owner;
    LocalMotionMemoryPool *pool;
    LocalMotionMemoryLeaseState state;
    uint64_t allocation_id;
    uint64_t generation;
    uint64_t requested_bytes;
    uint64_t charged_bytes;
    uint64_t alignment_bytes;
    uint64_t offset;
    uint64_t origin_plan_id;
    uint64_t origin_task_id;
    uint64_t origin_task_invocation;
    uint64_t origin_task_allocation_sequence;
    uint64_t origin_task_allocation_ordinal;
    uint8_t origin_task_allocation_is_scratch;
    uint64_t release_task_id;
    uint64_t request_sequence;
    uint64_t release_sequence;
    void *pointer;
    void *retired_pointer;
    _Atomic uint32_t references;
    /* Additional persistent objects sharing this spill range. Pool lock. */
    uint32_t extra_spill_owners;
    int logical_freed;
    uint8_t retirement_preparing;
    int plan_owned;
    int ever_plan_owned;
    int framework_free_seen;
    LocalMotionObject *bound_object;
    LocalMotionLeaseUseRecord *uses;
    /* Queue-owned alias of ``uses`` while ordinary events are pending. */
    LocalMotionLeaseUseRecord *retirement_requirements;
    LocalMotionEventLease *retirement_event;
    uint64_t retirement_enqueued_generation;
    /*
     * A causal successor owns a future claim on this exact physical range.
     * The predecessor remains the pool's range owner until either its
     * completion is observed or the successor's stream has accepted the
     * published dependency. Exactly one successor may exist.
     */
    struct LocalMotionMemoryLease *causal_predecessor;
    struct LocalMotionMemoryLease *causal_successor;
    uint64_t causal_predecessor_generation;
    LocalMotionEventLease *causal_event;
    uint8_t causal_dependency_expected;
    struct LocalMotionMemoryLease *ownership_next;
    struct LocalMotionMemoryLease *free_record_next;
    struct LocalMotionMemoryLease *id_index_next;
    struct LocalMotionMemoryLease *pointer_index_next;
    struct LocalMotionMemoryLease *reusable_index_next;
    struct LocalMotionMemoryLease *active_next;
    struct LocalMotionMemoryLease **active_previous_link;
    /*
     * Dispatcher-local frees are linked directly to the active task scope.
     * A lease stays linked when it is reused within that task; after_task()
     * examines its final state exactly once instead of scanning every active
     * execution lease.
     */
    struct LocalMotionMemoryLease *task_retirement_next;
    uint8_t task_retirement_linked;
    struct LocalMotionMemoryLease *pool_next;
    struct LocalMotionMemoryLease **pool_previous_link;
    uint8_t in_reusable_index;
    uint8_t in_id_index;
    uint8_t in_pointer_index;
    uint8_t metadata_in_use;
    /*
     * The pool range allocator owns ordinary leases.  A borrowed lease names
     * bytes inside a separately owned parent range (for example, one admitted
     * plan slice) and therefore must never free those bytes independently.
     */
    uint8_t owns_pool_range;
} LocalMotionMemoryLease;

typedef struct LocalMotionRetirementRecord {
    LocalMotionMemoryLease *allocation;
    LocalMotionMemoryPool *pool;
    struct LocalMotionPlan *plan_owner;
    uint64_t allocation_id;
    uint64_t allocation_generation;
    /*
     * The queue owns these immutable requirements.  The allocation borrows
     * the same pointers while its generation remains retirement-pending so
     * the allocator can make causal-reuse decisions without copying them.
     */
    LocalMotionLeaseUseRecord *requirements;
    LocalMotionEventLease *task_completion_event;
    struct LocalMotionRetirementRecord *next;
    struct LocalMotionRetirementRecord *free_next;
    uint8_t pool_owned;
} LocalMotionRetirementRecord;

typedef struct LocalMotionRetirementRecordBlock {
    LocalMotionRetirementRecord *records;
    uint64_t count;
    struct LocalMotionRetirementRecordBlock *next;
} LocalMotionRetirementRecordBlock;

/*
 * Producers publish only fully described retirements.  The worker thread
 * detaches the complete list before inspecting event state, so neither event
 * polling nor pending-list traversal holds this lock.  Device-pool ownership
 * is entered separately and only for the final validated range release.
 */
typedef struct LocalMotionRetirementQueue {
    pthread_mutex_t lock;
    LocalMotionRetirementRecord *head;
    LocalMotionRetirementRecord *tail;
    LocalMotionRetirementRecord *free_head;
    LocalMotionRetirementRecordBlock *blocks;
    _Atomic uint64_t count;
    uint64_t capacity;
    uint64_t available;
    uint64_t in_use;
    uint64_t peak_in_use;
    uint64_t growth_rejections;
    uint8_t lock_initialized;
    uint8_t sealed;
} LocalMotionRetirementQueue;

typedef struct LocalMotionRetirementWork {
    uint8_t pool_busy;
} LocalMotionRetirementWork;

typedef struct LocalMotionObjectLocation {
    LocalMotionMemoryLease *lease;
    uint64_t version;
    uint8_t current;
    uint8_t owns_lease;
} LocalMotionObjectLocation;

int localmotion_range_initialize(
    LocalMotionRangeAllocator *allocator,
    uint64_t capacity
);

int localmotion_range_initialize_with_nodes(
    LocalMotionRangeAllocator *allocator,
    uint64_t capacity,
    LocalMotionRange *nodes,
    uint64_t node_capacity
);

int localmotion_range_clone_extended_with_nodes(
    const LocalMotionRangeAllocator *source,
    uint64_t capacity,
    LocalMotionRangeAllocator *destination,
    LocalMotionRange *nodes,
    uint64_t node_capacity
);

void localmotion_range_destroy(LocalMotionRangeAllocator *allocator);

int localmotion_range_allocate(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
);

int localmotion_range_allocate_best_fit_low(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
);

int localmotion_range_allocate_best_fit_high(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
);

int localmotion_range_allocate_highest(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t minimum_offset,
    uint64_t *offset
);

int localmotion_range_allocate_at(
    LocalMotionRangeAllocator *allocator,
    uint64_t offset,
    uint64_t bytes
);

int localmotion_range_free(
    LocalMotionRangeAllocator *allocator,
    uint64_t offset,
    uint64_t bytes
);

uint64_t localmotion_range_free_bytes(
    const LocalMotionRangeAllocator *allocator
);

uint64_t localmotion_range_free_prefix(
    const LocalMotionRangeAllocator *allocator
);

uint64_t localmotion_range_largest_free(
    const LocalMotionRangeAllocator *allocator
);

/*
 * Every kind this runtime can supply memory for: its own first, then whatever
 * the config registered. One lookup serves both, which is the point -- nothing
 * asks whether a pool is remote.
 */
typedef struct LocalMotionPoolMemoryTable {
    LocalMotionPoolMemoryDescription *entries;
    uint32_t count;
} LocalMotionPoolMemoryTable;

int localmotion_pool_memory_table_initialize(
    LocalMotionPoolMemoryTable *table,
    LocalMotionRuntime *runtime,
    const LocalMotionPoolMemoryDescription *registered,
    uint32_t registered_count
);
void localmotion_pool_memory_table_destroy(LocalMotionPoolMemoryTable *table);

/* The entry for a kind, or NULL if none supplies it. */
const LocalMotionPoolMemoryDescription *localmotion_pool_memory_for_kind(
    const LocalMotionPoolMemoryTable *table, uint8_t kind
);

void localmotion_builtin_pool_memory_describe(
    LocalMotionRuntime *runtime,
    LocalMotionPoolMemoryDescription descriptions[2]
);

int localmotion_memory_pool_initialize(
    LocalMotionMemoryPool *pool,
    uint32_t pool_id,
    const LocalMotionPoolMemoryDescription *memory,
    uint8_t kind,
    uint64_t capacity,
    uint64_t minimum_alignment
);

void localmotion_memory_pool_close(LocalMotionMemoryPool *pool);

LocalMotionStatus localmotion_memory_pool_reserve_lease_records(
    LocalMotionMemoryPool *pool,
    uint64_t minimum_free_records
);

LocalMotionLeaseUseRecord *localmotion_memory_pool_acquire_use_record_locked(
    LocalMotionMemoryPool *pool
);

int localmotion_memory_pool_release_use_records_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionLeaseUseRecord *records
);

void localmotion_memory_pool_lock_foreground(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_unlock_foreground(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_declare_reservation(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_relinquish_reservation(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_lock_reservation(LocalMotionMemoryPool *pool);

int localmotion_memory_pool_try_lock_reservation(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_unlock_reservation(LocalMotionMemoryPool *pool);

int localmotion_memory_pool_try_lock_reclamation(LocalMotionMemoryPool *pool);

void localmotion_memory_pool_unlock_reclamation(LocalMotionMemoryPool *pool);

int localmotion_memory_pool_reserve_locked(
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionMemoryPlacement placement,
    uint64_t *offset
);

int localmotion_memory_pool_release_locked(
    LocalMotionMemoryPool *pool,
    uint64_t offset,
    uint64_t bytes
);

/* Reserve exactly [offset, offset + bytes): 0 when taken, 1 while any of it
   is not free, -1 for a range outside the pool. */
int localmotion_memory_pool_reserve_at_locked(
    LocalMotionMemoryPool *pool,
    uint64_t offset,
    uint64_t bytes
);

int localmotion_memory_pool_reserve_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionMemoryPlacement placement
);

int localmotion_memory_pool_release_lease_locked(
    LocalMotionMemoryLease *lease
);

int localmotion_memory_pool_mark_reserved_locked(
    LocalMotionMemoryLease *lease
);

int localmotion_memory_pool_begin_retirement_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease *dependency_event,
    int dependency_expected
);

int localmotion_memory_pool_publish_retirement_dependency_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease *dependency_event
);

int localmotion_memory_pool_cancel_retirement_locked(
    LocalMotionMemoryLease *lease
);

int localmotion_memory_pool_reserve_causal_successor_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *successor,
    uint64_t bytes,
    uint64_t alignment
);

int localmotion_memory_pool_can_reserve_after_releases_locked(
    const LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment
);

int localmotion_memory_pool_find_release_frontier_locked(
    const LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionMemoryLease **frontier,
    uint64_t frontier_capacity,
    uint64_t *frontier_count
);

int localmotion_memory_pool_acquire_reserved_lease_locked(
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease **dependency_event
);

int localmotion_memory_pool_cancel_reservation_locked(
    LocalMotionMemoryLease *lease
);

int localmotion_memory_pool_adopt_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t offset
);

int localmotion_memory_pool_adopt_borrowed_lease_locked(
    LocalMotionMemoryPool *pool,
    LocalMotionMemoryLease *lease,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t offset
);

uint64_t localmotion_memory_pool_free_bytes_locked(
    const LocalMotionMemoryPool *pool
);

uint64_t localmotion_memory_pool_free_prefix_locked(
    const LocalMotionMemoryPool *pool
);

uint64_t localmotion_memory_pool_largest_free_locked(
    const LocalMotionMemoryPool *pool
);

void *localmotion_memory_pool_pointer(
    const LocalMotionMemoryPool *pool,
    uint64_t offset
);

LocalMotionMemoryPool *localmotion_runtime_pool(
    LocalMotionRuntime *runtime,
    uint32_t pool_id
);

const LocalMotionMemoryPool *localmotion_runtime_pool_const(
    const LocalMotionRuntime *runtime,
    uint32_t pool_id
);

/* Whether anything is still on its way to freeing capacity in this pool.
 *
 * This is what a thread waiting for room must watch. The capacity epoch says
 * capacity *moved*; this says capacity is *still coming*. They are not the
 * same, because work can drain without freeing a range -- and a wait that
 * watches only the epoch then waits for an event that has already happened.
 */
static inline int localmotion_memory_pool_has_release_source(
    const LocalMotionMemoryPool *pool
) {
    return atomic_load_explicit(
        &pool->pending_retirements, memory_order_acquire
    ) != 0U || atomic_load_explicit(
        &pool->pending_capacity_actions, memory_order_acquire
    ) != 0U;
}


LocalMotionObjectLocation *localmotion_object_location(
    LocalMotionObject *object,
    uint32_t pool_id
);


LocalMotionObjectLocation *localmotion_plan_execution_location(
    const LocalMotionPlan *plan,
    LocalMotionObject *object
);

LocalMotionObjectLocation *localmotion_plan_spill_location(
    const LocalMotionPlan *plan,
    LocalMotionObject *object
);

LocalMotionMemoryLease *localmotion_find_lease(
    LocalMotionMemoryPool *pool,
    uint64_t allocation_id
);

LocalMotionMemoryLease *localmotion_find_lease_by_pointer(
    LocalMotionMemoryPool *pool,
    const void *pointer
);

/*
 * Who a lease is made for. The two halves travel together because a task id is
 * plan-local -- task 1112 exists in every plan -- so neither half identifies
 * anything on its own once a pool carries more than one plan's work.
 *
 * It is a parameter rather than something read from the running thread's scope,
 * because the origin belongs to the work and not to the thread doing it: a
 * pre-task action batch creates leases for a task it is not running.
 */
typedef struct LocalMotionAllocationOrigin {
    uint64_t plan_id;
    uint64_t task_id;
} LocalMotionAllocationOrigin;

/* No plan and no scope made this: a provider taking its own workspace between
 * tasks. A lease stamped with it reports no scope, which is what tells a plan's
 * cleanup that the range is not its to reclaim. */
#define LOCALMOTION_ALLOCATION_ORIGIN_NONE             \
    ((LocalMotionAllocationOrigin){                    \
        .plan_id = 0U,                                 \
        .task_id = LOCALMOTION_RUNTIME_NO_ID           \
    })

/* A runtime-owned object's storage. No plan either, but unlike the above it
 * backs something the program named and any number of plans may bind it, so it
 * is reported as its own scope rather than as nothing. */
#define LOCALMOTION_ALLOCATION_ORIGIN_RUNTIME_OBJECT       \
    ((LocalMotionAllocationOrigin){                        \
        .plan_id = 0U,                                     \
        .task_id = LOCALMOTION_RUNTIME_OBJECT_SCOPE_ID     \
    })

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

/* Named for the role because it really is one: a fixed placement belongs to the
 * plan's execution pool, which the plan chose. The other creators take whatever
 * pool they are given and carry no role in their names. */
LocalMotionStatus localmotion_create_fixed_execution_lease_locked(
    LocalMotionPlan *plan,
    const LocalMotionFixedPlacementDescription *placement,
    int plan_owned,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
);

LocalMotionStatus localmotion_create_successor_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionAllocationOrigin origin,
    LocalMotionMemoryLease **record
);

int localmotion_acquire_reserved_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *lease,
    LocalMotionEventLease **dependency_event
);

void localmotion_cancel_reservation_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *lease
);

void localmotion_release_lease_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *allocation
);

LocalMotionMemoryLease *localmotion_memory_pool_acquire_lease_record_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    LocalMotionAllocationOrigin origin
);

void localmotion_memory_lease_retain(LocalMotionMemoryLease *lease);

void localmotion_memory_lease_release(LocalMotionMemoryLease *lease);

void localmotion_memory_pool_try_recycle_lease_record_locked(
    LocalMotionMemoryLease *lease
);

LocalMotionStatus localmotion_publish_task_retirement_event(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionBackendStream stream
);

void localmotion_finalize_aborted_task_retirements(
    LocalMotionRuntime *runtime,
    uint64_t task_id
);

int localmotion_retirement_queue_initialize(
    LocalMotionRetirementQueue *queue
);

LocalMotionStatus localmotion_retirement_queue_reserve(
    LocalMotionRetirementQueue *queue,
    uint64_t minimum_free_records
);

void localmotion_retirement_queue_destroy(
    LocalMotionRuntime *runtime,
    LocalMotionRetirementQueue *queue
);

LocalMotionStatus localmotion_retirement_enqueue_locked(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *allocation
);

LocalMotionRetirementWork localmotion_handle_retirements(
    LocalMotionRuntime *runtime
);

int localmotion_has_actionable_retirement(LocalMotionRuntime *runtime);

void localmotion_publish_pool_geometry_locked(LocalMotionMemoryPool *pool);

#endif
