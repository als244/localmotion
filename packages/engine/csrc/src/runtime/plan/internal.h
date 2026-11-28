#ifndef LOCALMOTION_RUNTIME_PLAN_INTERNAL_H
#define LOCALMOTION_RUNTIME_PLAN_INTERNAL_H

/*
 * A plan: its objects, its tasks, and the fixed layout it was admitted under.
 *
 * The plan owns the tables that map plan-scoped identifiers to runtime state,
 * and the placement each execution lease was certified at.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include <localmotion/runtime.h>

#include "../tasks/internal.h"
#include "../transfers/internal.h"

typedef struct LocalMotionFixedRuntimeDependency {
    LocalMotionFixedDependencyDescription description;
    struct LocalMotionQueuedAction *predecessor_action;
    LocalMotionTaskRecord *predecessor_task;
} LocalMotionFixedRuntimeDependency;

typedef struct LocalMotionFixedLayoutState {
    uint64_t slice_offset;
    uint64_t slice_bytes;
    LocalMotionFixedPlacementDescription *placements;
    uint64_t placement_count;
    LocalMotionFixedRuntimeDependency *dependencies;
    uint64_t dependency_count;
    /* The plan whose slice this layout was admitted into, or NULL when the
       layout reserved its own; set and read under the pool's reservation. */
    LocalMotionPlan *slab_owner;
    /* How many other plans' layouts are admitted into this plan's slice. */
    uint32_t slab_sharers;
    uint8_t active;
    uint8_t sealed;
    /* The slice this plan reserved is lent back to the pool between calls,
       for planning; set and read under the pool's reservation. */
    uint8_t lent;
} LocalMotionFixedLayoutState;

typedef struct LocalMotionObjectAcquisitionRecord
    LocalMotionObjectAcquisitionRecord;

struct LocalMotionObjectAcquisitionRecord {
    LocalMotionPlan *plan_owner;
    LocalMotionObject **objects;
    uint32_t object_count;
    LocalMotionObject **unique_objects;
    uint32_t unique_object_count;
    uint32_t *object_unique_indices;
    uint32_t *unique_first_positions;
    struct LocalMotionObjectAcquisitionRecord *ownership_next;
};

typedef struct LocalMotionPlanObjectBinding {
    uint64_t plan_object_id;
    LocalMotionObject *object;
    uint8_t consistency;
    struct LocalMotionPlanObjectBinding *hash_next;
    struct LocalMotionPlanObjectBinding *ownership_next;
} LocalMotionPlanObjectBinding;

typedef struct LocalMotionPlanObjectTable {
    pthread_rwlock_t lock;
    LocalMotionPlanObjectBinding **by_id;
    LocalMotionPlanObjectBinding *owned_head;
    uint64_t bucket_count;
    uint8_t lock_initialized;
} LocalMotionPlanObjectTable;

struct LocalMotionPlan {
    LocalMotionRuntime *runtime;
    uint64_t plan_id;
    LocalMotionMemoryPool *execution_pool;
    LocalMotionMemoryPool *spill_pool;
    LocalMotionRouteState *fetch_route;
    LocalMotionRouteState *evict_route;
    LocalMotionPlanObjectTable object_bindings;
    LocalMotionTaskTable tasks;
    LocalMotionObjectAcquisitionRecord *object_acquisitions;
    LocalMotionFixedLayoutState fixed_layout;
    pthread_mutex_t lifecycle_lock;
    _Atomic uint32_t active_task_scopes;
    _Atomic uint64_t pending_actions;
    _Atomic uint64_t pending_retirements;
    _Atomic uint8_t closing;
    _Atomic uint8_t closed;
    uint8_t lifecycle_lock_initialized;
    uint8_t object_bindings_initialized;
    uint8_t tasks_initialized;
    struct LocalMotionPlan *ownership_next;
    struct LocalMotionPlan **ownership_previous_link;
};

int localmotion_plan_registry_claim(
    LocalMotionRuntime *runtime,
    uint64_t plan_id,
    LocalMotionPlan *plan
);

void localmotion_plan_registry_release(
    LocalMotionRuntime *runtime,
    uint64_t plan_id,
    const LocalMotionPlan *plan
);

int localmotion_plan_registry_initialize(LocalMotionRuntime *runtime);

void localmotion_plan_registry_destroy(LocalMotionRuntime *runtime);


int localmotion_plan_object_table_initialize(
    LocalMotionPlanObjectTable *table,
    uint64_t bucket_count
);

void localmotion_plan_object_table_destroy(LocalMotionPlanObjectTable *table);

void localmotion_plan_object_table_clear(LocalMotionPlanObjectTable *table);

LocalMotionObject *localmotion_plan_object_acquire(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    uint8_t *consistency
);

LocalMotionStatus localmotion_fixed_layout_reserve_slice(
    LocalMotionPlan *plan,
    uint64_t bytes
);

LocalMotionStatus localmotion_fixed_layout_clear(
    LocalMotionPlan *plan
);

void localmotion_fixed_layout_destroy(LocalMotionPlan *plan);

const LocalMotionFixedPlacementDescription *
localmotion_fixed_layout_find_placement(
    const LocalMotionPlan *plan,
    uint8_t kind,
    uint64_t task_id,
    uint64_t ordinal,
    uint64_t object_id
);

LocalMotionStatus localmotion_fixed_layout_adopt_execution_lease_locked(
    LocalMotionPlan *plan,
    LocalMotionMemoryLease *lease,
    uint64_t relative_offset,
    uint64_t bytes,
    uint64_t alignment
);

int localmotion_fixed_layout_dependencies_published(
    LocalMotionPlan *plan,
    uint8_t successor_kind,
    uint64_t task_id,
    uint64_t ordinal,
    uint64_t invocation
);

LocalMotionStatus localmotion_fixed_layout_insert_dependency_waits(
    LocalMotionPlan *plan,
    uint8_t successor_kind,
    uint64_t task_id,
    uint64_t ordinal,
    uint64_t invocation,
    LocalMotionBackendStream stream
);

LocalMotionStatus localmotion_fixed_layout_wait_for_dependencies(
    LocalMotionPlan *plan,
    uint8_t successor_kind,
    uint64_t task_id,
    uint64_t ordinal,
    uint64_t invocation,
    LocalMotionBackendStream stream
);

/*
 * Resolves every planned task allocation's range-reuse dependency at the task
 * boundary rather than at the allocation that first needs the range, so the
 * stall falls in an interval the boundary owns.
 */
LocalMotionStatus localmotion_fixed_layout_wait_for_task_allocations(
    LocalMotionPlan *plan,
    uint64_t task_id,
    uint64_t invocation,
    LocalMotionBackendStream stream
);

void localmotion_plan_destroy_all(LocalMotionRuntime *runtime);

#endif
