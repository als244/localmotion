/* Admitting a plan: what it needs resident, and what it may move. */

#ifndef LOCALMOTION_RUNTIME_PLAN_H
#define LOCALMOTION_RUNTIME_PLAN_H

#include <stdint.h>

#include <localmotion/localmotion.h>
#include <localmotion/backend.h>
#include <localmotion/runtime/vocabulary.h>
#include <localmotion/runtime/descriptions.h>
#include <localmotion/runtime/diagnostics.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------
 * Admitting a plan
 *
 * Tasks, initial allocations, the fixed layout, object acquisitions
 * and action batches. All of it before the first step runs.
 */

/* Admit one immutable task and return its direct repeated-path handle. */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_admit_task(
    LocalMotionPlan *plan,
    const LocalMotionTaskDescription *description,
    const LocalMotionTaskHandle **handle
);

/* The id a plan was created with, the inverse of `localmotion_runtime_plan`. */
LOCALMOTION_API uint64_t localmotion_plan_id(
    const LocalMotionPlan *plan
);

/* Borrow immutable identity already resolved by task admission. */
LOCALMOTION_API uint64_t localmotion_task_id(
    const LocalMotionTaskHandle *handle
);

LOCALMOTION_API const char *localmotion_task_trace_label(
    const LocalMotionTaskHandle *handle
);

/* Cold-path initial publication through one plan-local object binding. */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_publish_initial_allocation(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    const void *pointer,
    LocalMotionObjectBinding *binding
);

/*
 * Publish one framework allocation through a predecoded task-owned record.
 * The logical object is stable; REPLACE changes only its physical lease and
 * generation. This call is valid only inside the matching active task scope.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_task_publish_allocation(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    uint32_t publication_ordinal,
    const void *pointer,
    LocalMotionObjectBinding *binding
);

/* Validate a current or just-retired view through the same direct record. */
LOCALMOTION_API LocalMotionStatus
localmotion_task_validate_replacement_binding(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    uint32_t publication_ordinal,
    const void *retired_pointer,
    const void *successor_pointer
);

LOCALMOTION_API LocalMotionStatus
localmotion_plan_clear_tasks(LocalMotionPlan *plan);

/*
 * Actively wait until this plan has no claimed task scope, queued action or
 * task-owned retirement. Work admitted by other plans does not participate.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_wait_idle(LocalMotionPlan *plan);

/*
 * Copies and validates one immutable physical-layout certificate and reserves
 * its single parent slice. Task and action identities are resolved when
 * localmotion_plan_seal_fixed_layout() is called after task admission.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_admit_fixed_layout(
    LocalMotionPlan *plan,
    const LocalMotionFixedLayoutDescription *description
);

/*
 * Admit a layout into the slice `other` holds instead of reserving one: the
 * layout is placed at that slice's offset and must fit inside it. Plans whose
 * layouts share a slice never run at once -- a call begins only once every
 * plan placing into the slice has drained, and only if nothing is live in it
 * (localmotion_plan_require_empty_layout()) -- so the bytes serve each in turn
 * and are held once. When `other` shares a slice itself, the layout goes into
 * the slice of the plan that reserved it, its owner, which cannot be cleared
 * while another layout is admitted into its slice, so it is cleared last.
 * Refused while the slice is lent.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_admit_fixed_layout_in(
    LocalMotionPlan *plan,
    const LocalMotionFixedLayoutDescription *description,
    LocalMotionPlan *other
);

/*
 * Lend the slice this plan reserved back to its pool between calls, so that
 * planning another plan can allocate in those bytes like any free range
 * instead of finding the pool full of slices no call is using. Only the plan
 * that reserved a slice lends it, and only while nothing a call placed is live
 * or retiring in the pool; lending an empty layout does nothing. While the
 * slice is lent, no call of this plan or of a plan sharing its slice places
 * anything, no layout is admitted into it, and no slice is reserved in the
 * pool: localmotion_plan_reclaim_fixed_layout() takes it back first.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_lend_fixed_layout(LocalMotionPlan *plan);

/*
 * Take back the slice localmotion_plan_lend_fixed_layout() lent, at the offset
 * it had. Refused, and the slice stays lent, while anything allocated in the
 * meantime -- live, or freed but not yet retired -- still lies in it. Taking
 * back a slice that is not lent does nothing.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_reclaim_fixed_layout(LocalMotionPlan *plan);

LOCALMOTION_API LocalMotionStatus
localmotion_plan_seal_fixed_layout(LocalMotionPlan *plan);

/*
 * Refuse unless nothing is live inside this plan's fixed layout. A frontend
 * asks between calls, once the work of every plan placing into these bytes
 * has drained: everything a call places is gone by then, the writeback that
 * finishes after the call returns included, so a survivor is something the
 * next call would overwrite. The first one found is latched as a plan
 * violation naming the task that made it, its allocation and its size. A
 * plan admitted without a layout passes.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_require_empty_layout(LocalMotionPlan *plan);

/*
 * Admit one immutable ordered object set for non-execution acquisition, such
 * as returning public outputs to a frontend. Duplicate identities are
 * expanded from one retained snapshot and one readiness wait. The borrowed
 * handle remains valid until the plan is cleared or destroyed.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_plan_admit_object_acquisition(
    LocalMotionPlan *plan,
    const uint64_t *object_ids,
    uint32_t object_count,
    const LocalMotionObjectAcquisitionHandle **handle
);

/* Hand one acquired ordinal to caller ownership through its direct object. */
LOCALMOTION_API LocalMotionStatus
localmotion_transfer_acquired_object_to_caller(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectAcquisitionHandle *handle,
    uint32_t object_ordinal,
    LocalMotionBackendStream consumer_stream,
    const void *expected_pointer,
    uint64_t expected_generation,
    uint64_t expected_allocation_id,
    LocalMotionAllocation *allocation
);

#ifdef __cplusplus
}
#endif

#endif
