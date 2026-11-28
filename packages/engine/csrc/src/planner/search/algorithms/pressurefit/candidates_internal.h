#ifndef LOCALMOTION_PLANNER_CANDIDATES_INTERNAL_H
#define LOCALMOTION_PLANNER_CANDIDATES_INTERNAL_H

#include "residency_internal.h"

#include <stddef.h>
#include <stdint.h>

#include <localmotion/planner.h>
#include "../../../internal.h"
#include <localmotion/pressurefit/pressurefit.h>

typedef struct LocalMotionPressureFitProblem {
    uint32_t abi_version;
    /* What any code judging this problem's schedules needs. */
    LocalMotionScheduleContext context;
    const LocalMotionPressureFitResidencyProblem *residency;
    /* The seed residency, shared read-only by every worker. */
    const LocalMotionResidency *seed;
    /* The plan to beat: a plan for this resolved program already in hand --
       found at a smaller capacity, say -- or NULL. The search measures it at
       this capacity before any candidate runs and answers with it unless a
       candidate does strictly better, so a search given one never answers
       worse than it. Its aliases and tasks index this problem. */
    const LocalMotionIndexedSchedule *incumbent;
} LocalMotionPressureFitProblem;
/*
 * Evaluate several already-resolved problems together, on one set of worker
 * threads. This is what localmotion_pressurefit_search() runs once it has
 * resolved its input; a caller reaches it through that.
 */
LocalMotionStatus
localmotion_pressurefit_evaluate_resolved(
    const LocalMotionPressureFitProblem *problems,
    uint32_t problem_count,
    const LocalMotionPressureFitOptions *options,
    LocalMotionPressureFitResult *results
);
#include <localmotion/simulator.h>

typedef struct LocalMotionScheduleStorage {
    LocalMotionIndexedSchedule value;
    uint32_t action_capacity;
    uint32_t initial_capacity;
    uint32_t final_capacity;
} LocalMotionScheduleStorage;

typedef struct LocalMotionScheduleFacts {
    const LocalMotionPressureFitProblem *problem;
    /* What the plan being emitted has given back, per [device][boundary], or
     * NULL for none. The emitter places fetches and evictions against the
     * capacity it believes it has, so a plan built at a smaller capacity has
     * to be emitted against that one too -- the same array the reducer adds
     * to its own occupancy. */
    const uint64_t *extra_pressure;
    uint32_t alias_count;
    uint32_t task_count;
    uint32_t boundary_count;
    uint32_t device_count;
} LocalMotionScheduleFacts;

/*
 * A physical-admission repair constrains one logical fetch interval, identified
 * by the object and its next consumer.  The bounds survive residency
 * re-emission; addresses remain entirely dynamic.
 */
typedef struct LocalMotionFetchTriggerConstraint {
    uint32_t alias;
    uint32_t consumer_task;
    uint32_t minimum_trigger;
    uint32_t maximum_trigger;
} LocalMotionFetchTriggerConstraint;

/* Keep one logical object absent at one residency boundary. */
int localmotion_schedule_facts_create(
    const LocalMotionPressureFitProblem *problem,
    LocalMotionScheduleFacts *facts
);

void localmotion_schedule_facts_destroy(LocalMotionScheduleFacts *facts);

int localmotion_schedule_storage_create(
    uint32_t alias_count,
    LocalMotionScheduleStorage *storage
);

void localmotion_schedule_storage_clear(LocalMotionScheduleStorage *storage);

void localmotion_schedule_storage_destroy(LocalMotionScheduleStorage *storage);

int localmotion_schedule_storage_copy(
    LocalMotionScheduleStorage *destination,
    const LocalMotionScheduleStorage *source
);

/* Hold a copy of a schedule that arrived from outside the search. */
int localmotion_schedule_storage_assign(
    LocalMotionScheduleStorage *destination,
    const LocalMotionIndexedSchedule *source
);

/* The best placed makespan so far, or zero when nothing has been placed.
 * Lock-free: the default search mode consults it for every plan that
 * simulated. */
uint64_t localmotion_best_placed_bound(const LocalMotionPressureFitBestPlaced *best);

/* Records `record` and keeps its own copy of `plan` if it beats what is
 * held, returning non-zero if it did. Internal because the plan it keeps is
 * an internal storage type; the rest of the gate is public. */
int localmotion_best_placed_offer(
    LocalMotionPressureFitBestPlaced *best,
    const LocalMotionPressureFitBestPlacedRecord *record,
    const LocalMotionScheduleStorage *plan
);

int localmotion_emit_indexed_schedule(
    const LocalMotionScheduleFacts *facts,
    const LocalMotionResidency *residency,
    uint8_t fetch_rule,
    int fetch_headroom,
    LocalMotionScheduleStorage *storage
);

/* The first task after `trigger` that reads `alias`, or UINT32_MAX. */
uint32_t localmotion_schedule_next_input_consumer(
    const LocalMotionScheduleFacts *facts,
    uint32_t alias,
    uint32_t trigger
);

int localmotion_delay_indexed_fetch(
    const LocalMotionScheduleFacts *facts,
    const LocalMotionSimulationResult *failure,
    LocalMotionScheduleStorage *storage,
    LocalMotionFetchTriggerConstraint *constraint
);

int localmotion_advance_indexed_fetch_to_release(
    const LocalMotionScheduleFacts *facts,
    uint32_t action_index,
    LocalMotionScheduleStorage *storage,
    LocalMotionFetchTriggerConstraint *constraint
);

int localmotion_apply_fetch_trigger_constraints(
    const LocalMotionScheduleFacts *facts,
    const LocalMotionFetchTriggerConstraint *constraints,
    uint32_t constraint_count,
    LocalMotionScheduleStorage *storage
);

#endif
