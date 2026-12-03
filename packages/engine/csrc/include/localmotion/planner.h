#ifndef LOCALMOTION_PLANNER_H
#define LOCALMOTION_PLANNER_H

#include <stdint.h>
#include <localmotion/localmotion.h>

#include <localmotion/simulator.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOCALMOTION_PLANNER_NO_INDEX UINT32_MAX
#define LOCALMOTION_PLANNER_DIGEST_BYTES 32U

#define LOCALMOTION_ADMISSION_NO_DEPENDENCY UINT64_MAX
#define LOCALMOTION_ADMISSION_NO_OPERATION UINT64_MAX
#define LOCALMOTION_ADMISSION_NO_LEASE UINT64_MAX

/* Planning statuses are in the shared vocabulary; see <localmotion/status.h>. */

/*
 * A schedule in indexed form: every identifier is the contiguous task or
 * alias index in the simulation program it was placed over. A search returns
 * these inside its own result, which owns the arrays and says when they are
 * released.
 */
typedef struct LocalMotionIndexedSchedule {
    uint32_t action_count;
    uint32_t *action_trigger_tasks;
    uint32_t *action_aliases;
    uint8_t *action_kinds;
    uint32_t initial_count;
    uint32_t *initial_aliases;
    uint8_t *initial_locations;
    uint32_t final_count;
    uint32_t *final_aliases;
    uint8_t *final_locations;
} LocalMotionIndexedSchedule;

/*
 * Schedule-invariant physical ownership facts for one execution pool.
 * Offsets have task_count + 1 entries and index the corresponding flattened
 * workspace-extent or alias arrays. Workspace extents are the simultaneously
 * live anonymous allocation multiset, not one artificial contiguous range.
 * Storage handoffs transfer a live lease from source to destination without
 * allocating. The arrays are borrowed for evaluation.
 */
typedef struct LocalMotionAdmissionFacts {
    uint32_t abi_version;
    uint32_t task_count;
    uint32_t alias_count;
    uint64_t pool_capacity_bytes;
    uint64_t object_capacity_bytes;
    uint64_t minimum_alignment;
    const uint32_t *task_workspace_offsets;
    const uint64_t *task_workspace_extent_bytes;
    const uint32_t *fresh_output_offsets;
    const uint32_t *fresh_output_aliases;
    const uint32_t *replacement_offsets;
    const uint32_t *replacement_aliases;
    const uint32_t *handoff_offsets;
    const uint32_t *handoff_source_aliases;
    const uint32_t *handoff_destination_aliases;
    uint32_t allocation_slot_count;
    const uint32_t *task_allocation_offsets;
    const uint32_t *task_allocation_slots;
    const uint64_t *task_allocation_bytes;
    const uint32_t *task_allocation_aliases;
    const uint8_t *task_allocation_kinds;
} LocalMotionAdmissionFacts;

/* The part of a planning problem that is not about how it is searched.
 *
 * Certifying a schedule, digesting it, and replaying it through the pool
 * are the same questions whichever search produced the schedule: they need
 * the machine it runs on, the topology it must fit, and the names its
 * aliases and tasks are written under. Every search embeds one of these, so
 * generic code takes a pointer to it and never sees the search's own input.
 */
typedef struct LocalMotionScheduleContext {
    const LocalMotionSimulationProgram *simulation;
    const LocalMotionAdmissionFacts *admission;
    /* The same topology, supplied for placement alone.
     *
     * `admission` above switches on the dynamic-pool replay, which is a
     * stricter and different question: it rejects schedules that certified
     * fixed placement accepts, so a search that prefilters through it
     * discards plans that would have run. Placement needs the topology
     * without that prefilter, so it is passed separately and the two are
     * deliberately not the same field. NULL leaves plans unplaced, which is
     * how a caller opts out of measuring layouts during the search. */
    const LocalMotionAdmissionFacts *placement;

    /* JSON-escaped identifier payloads, without surrounding quotes. */
    const char *const *alias_json_names;
    const char *const *task_json_names;
} LocalMotionScheduleContext;

/*
 * Schedule-invariant input to a search: the problem before any schedule
 * exists for it. A search resolves this into whatever it evaluates.
 */
typedef struct LocalMotionIndexedProblem {
    uint32_t abi_version;
    /* What any code judging this problem's schedules needs. */
    LocalMotionScheduleContext context;
    /* A rank per device, which breaks ties between devices so an answer does
       not depend on the order the devices arrived in. */
    const uint32_t *device_priority;

    /* The plan to beat: a plan for this problem already in hand -- found at
       a smaller capacity, say -- or NULL. A search given one measures it
       before its own candidates and never answers worse than it. Its aliases
       and tasks index this problem. */
    const LocalMotionIndexedSchedule *incumbent;
} LocalMotionIndexedProblem;

/* Caller-owned output buffers for one selected schedule's exact admission. */
typedef struct LocalMotionScheduleAdmissionResult {
    uint32_t status;
    uint64_t decision_digest;
    uint64_t peak_allocated_bytes;
    uint64_t peak_reserved_bytes;
    uint64_t peak_fragmentation_bytes;
    uint64_t error_operation_index;
    uint64_t error_requested_bytes;
    uint64_t error_free_bytes;
    uint64_t error_largest_free_range_bytes;
    uint64_t initial_physical_bytes;

    int64_t *task_start_deltas;
    int64_t *task_completion_deltas;
    uint32_t task_capacity;
    int64_t *action_trigger_deltas;
    int64_t *action_completion_deltas;
    uint32_t action_capacity;
    uint32_t *reuse_predecessor_actions;
    uint32_t *reuse_predecessor_tasks;
    uint32_t *reuse_successor_tasks;
    uint32_t *reuse_successor_actions;
    uint32_t reuse_capacity;
    uint32_t reuse_count;
} LocalMotionScheduleAdmissionResult;

LOCALMOTION_API LocalMotionStatus
localmotion_evaluate_schedule_admission(
    const LocalMotionSimulationProgram *simulation,
    const LocalMotionAdmissionFacts *admission,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionScheduleAdmissionResult *result
);

/* The pool operations a schedule implies, with the provenance a fixed layout
 * needs: why each lease exists, and which task or action it belongs to.
 *
 * `localmotion_admission_operation_bounds` reports how many entries the arrays
 * below must hold; `localmotion_build_admission_operations` fills them. All
 * arrays are caller-owned, so the builder allocates nothing the caller must
 * release.
 */
typedef struct LocalMotionAdmissionOperations {
    /* Caller-owned, `operation_capacity` entries each, indexed alike. An
     * operation's sequence is its index. */
    uint64_t *lease_ids;
    /* The completion a reuse of this lease's address must wait for, or
     * LOCALMOTION_ADMISSION_NO_DEPENDENCY where the operation publishes none. */
    uint64_t *dependency_ids;
    uint64_t *bytes;
    uint64_t *alignments;
    uint8_t *kinds;       /* LocalMotionAdmissionReplayOperationKind */
    uint8_t *purposes;    /* why the lease exists */
    uint8_t *boundaries;  /* where in the step it sits */
    uint32_t *indices;    /* which task or action, per the boundary */
    /* For a task allocation, its offset into the topology's flattened
     * allocation arrays; LOCALMOTION_PLANNER_NO_INDEX otherwise. This is what
     * ties a lease back to the allocation step that produced it. */
    uint32_t *allocation_offsets;
    uint64_t operation_capacity;

    /* Caller-owned, `lease_capacity` entries each. `lease_aliases` is the
     * alias a lease carries, or LOCALMOTION_PLANNER_NO_INDEX for anonymous
     * task workspace. The other two are the operations that create and retire
     * it, so a reader can go straight to a lease without scanning: several
     * operations touch each lease and most touch none that matters.
     * `lease_retires` is LOCALMOTION_ADMISSION_NO_OPERATION for a lease that
     * outlives the step. */
    uint32_t *lease_aliases;
    uint64_t *lease_starts;
    uint64_t *lease_retires;
    uint64_t lease_capacity;

    /* Filled by the builder. */
    uint64_t operation_count;
    uint64_t lease_count;
    uint64_t dependency_count;

    /* Bytes each transfer lane must move. A schedule cannot finish sooner
     * than its busiest lane, so these bound its makespan without simulating. */
    uint64_t fetch_bytes;
    uint64_t evict_bytes;
} LocalMotionAdmissionOperations;

LOCALMOTION_API LocalMotionStatus
localmotion_admission_operation_bounds(
    const LocalMotionSimulationProgram *simulation,
    const LocalMotionAdmissionFacts *admission,
    const LocalMotionIndexedSchedule *schedule,
    uint64_t *operation_capacity,
    uint64_t *lease_capacity
);

LOCALMOTION_API LocalMotionStatus
localmotion_build_admission_operations(
    const LocalMotionSimulationProgram *simulation,
    const LocalMotionAdmissionFacts *admission,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionAdmissionOperations *result
);

/* One lease to place: how much space it needs, how that space must be
 * aligned, and the half-open interval over which it is live. Two leases
 * conflict when their intervals intersect, so leases whose intervals merely
 * touch may share an offset.
 *
 * Placement is told nothing else. It never sees lease identity: offsets come
 * back in input order, and the input index breaks every tie, so the result
 * depends only on the records and the order they arrive in.
 */
typedef struct LocalMotionLeaseLifetime {
    uint64_t bytes;
    uint64_t alignment;
    uint64_t start_ns;
    uint64_t end_ns;
} LocalMotionLeaseLifetime;

/* Everything about a lease except when it is live: why it exists, what it
 * belongs to, and where it sits in the operation order. Every identifier is an
 * index into the caller's own tables — no strings enter the planner.
 *
 * `causal_start` and `causal_end` are operation sequence numbers, not times.
 * They are what makes a shared offset safe: a layout may only reuse an address
 * when the predecessor's `causal_end` precedes the successor's `causal_start`,
 * which no amount of timing drift can change.
 */
typedef struct LocalMotionLeaseIdentity {
    uint64_t lease_id;
    uint64_t causal_start;
    uint64_t causal_end;
    uint32_t task;    /* LOCALMOTION_PLANNER_NO_INDEX where it names no task */
    uint32_t alias;   /* LOCALMOTION_PLANNER_NO_INDEX for anonymous workspace */
    uint32_t action;  /* LOCALMOTION_PLANNER_NO_INDEX unless an action made it */
    uint8_t purpose;  /* LocalMotionAdmissionPurpose */
} LocalMotionLeaseIdentity;

/* Resolving one schedule's operations into the lifetimes a layout places.
 *
 * The operations say which lease each one creates and retires; the simulated
 * intervals say when. Joining them is all this does. `dynamic_aliases` names
 * the caller-owned terminal aliases whose final lease must stay out of the
 * reusable fixed slice.
 */
typedef struct LocalMotionLeaseLifetimeProblem {
    uint32_t abi_version;
    const LocalMotionAdmissionOperations *operations;
    const LocalMotionAdmissionFacts *admission;
    const LocalMotionIndexedSchedule *schedule;
    const LocalMotionTaskInterval *task_intervals;
    uint32_t task_interval_count;
    const LocalMotionTransferInterval *transfer_intervals;
    uint32_t transfer_interval_count;
    uint64_t makespan_ns;
    const uint32_t *dynamic_aliases;
    uint32_t dynamic_alias_count;
} LocalMotionLeaseLifetimeProblem;

/* Caller-owned throughout; the builder allocates nothing the caller frees.
 *
 * `lifetimes` and `identities` hold `operations->lease_count` entries and are
 * indexed alike. Fixed leases occupy `[0, fixed_count)` and dynamic ones
 * follow, so placement runs on the prefix without a copy. Lease order is
 * preserved within each part.
 *
 * `allocation_step_leases` has one entry per flattened allocation step and
 * `alias_leases` one per alias: the lease each names when the step ends, or
 * LOCALMOTION_ADMISSION_NO_LEASE. They are what a certificate's lookup tables
 * are built from.
 */
typedef struct LocalMotionLeaseLifetimeResult {
    LocalMotionLeaseLifetime *lifetimes;
    LocalMotionLeaseIdentity *identities;
    uint64_t *allocation_step_leases;
    uint64_t *alias_leases;
    uint64_t lifetime_count;
    uint64_t fixed_count;
} LocalMotionLeaseLifetimeResult;

LOCALMOTION_API LocalMotionStatus localmotion_build_lease_lifetimes(
    const LocalMotionLeaseLifetimeProblem *problem,
    LocalMotionLeaseLifetimeResult *result
);

/* Fixed-offset placement of lease lifetimes within one execution-pool slice. */
typedef struct LocalMotionPlacementProblem {
    uint32_t abi_version;
    uint32_t lifetime_count;
    const LocalMotionLeaseLifetime *lifetimes;
    /* Per lifetime, nonzero leaves the lease out: its offset is not written
       and it is outside the span reported. NULL places every lease. */
    const uint8_t *excluded;
} LocalMotionPlacementProblem;

/* `offsets` is caller-owned and must hold `lifetime_count` entries, written in
 * input order. `required_bytes` is the span the assignment covers. */
typedef struct LocalMotionPlacementResult {
    uint64_t required_bytes;
    uint64_t *offsets;
} LocalMotionPlacementResult;

/* Reuse dependencies of a fixed layout: which earlier lease each lease takes
 * its address range from, and the completion that reuse waits for.
 *
 * `lifetimes`, `identities` and `offsets` hold `lifetime_count` entries,
 * indexed alike: the fixed prefix a placement assigned, with the offsets it
 * chose. `operations` and `schedule` are what the lifetimes were built from.
 * Leases are taken in causal order, and every lease whose address range a
 * later lease covers, wholly or in part, is that lease's predecessor. A
 * predecessor must retire before its successor is acquired, in operation
 * order, and its retirement must publish a completion dependency.
 */
typedef struct LocalMotionLayoutReuseProblem {
    uint32_t abi_version;
    const LocalMotionAdmissionOperations *operations;
    const LocalMotionIndexedSchedule *schedule;
    const LocalMotionLeaseLifetime *lifetimes;
    const LocalMotionLeaseIdentity *identities;
    const uint64_t *offsets;
    uint64_t lifetime_count;
} LocalMotionLayoutReuseProblem;

/* Why a layout was refused, on a result whose call returned
 * LOCALMOTION_STATUS_INVALID_OPERATIONS. */
enum LocalMotionLayoutReuseRefusal {
    LOCALMOTION_LAYOUT_REUSE_REFUSAL_NONE = 0,
    /* The predecessor is still live, in operation order, when the successor
       is acquired. */
    LOCALMOTION_LAYOUT_REUSE_REFUSAL_OVERLAP = 1,
    /* The predecessor's retirement publishes no completion dependency, or it
       outlives the step. */
    LOCALMOTION_LAYOUT_REUSE_REFUSAL_NO_DEPENDENCY = 2,
    /* The predecessor retires at the initial boundary, so no task completes
       it. */
    LOCALMOTION_LAYOUT_REUSE_REFUSAL_PREDECESSOR_WITHOUT_TASK = 3,
    /* The successor names neither a task nor an action to wait. */
    LOCALMOTION_LAYOUT_REUSE_REFUSAL_SUCCESSOR_WITHOUT_CONSUMER = 4,
};

/* Caller-owned, `capacity` entries each, indexed alike; `count` is written
 * with the number of dependencies, ordered by successor lease, then the
 * dependency waited for, then predecessor lease. When `count` exceeds
 * `capacity` the arrays are not written and the call returns
 * LOCALMOTION_STATUS_INVALID_ARGUMENT, so a caller sizes them from `count`
 * and calls again. A task or action that is not named is
 * LOCALMOTION_PLANNER_NO_INDEX; a successor always names at least one. */
typedef struct LocalMotionLayoutReuseResult {
    uint64_t *dependency_ids;
    uint64_t *predecessor_leases;
    uint8_t *predecessor_purposes;  /* LocalMotionAdmissionPurpose */
    uint32_t *predecessor_tasks;
    uint32_t *predecessor_actions;
    uint64_t *successor_leases;
    uint32_t *successor_tasks;
    uint32_t *successor_actions;
    uint64_t capacity;
    uint64_t count;
    uint32_t refusal;  /* LocalMotionLayoutReuseRefusal */
    uint64_t refusal_predecessor;
    uint64_t refusal_successor;
} LocalMotionLayoutReuseResult;

LOCALMOTION_API LocalMotionStatus localmotion_recover_layout_reuse(
    const LocalMotionLayoutReuseProblem *problem,
    LocalMotionLayoutReuseResult *result
);

/*
 * The size of one planner structure, so a caller mirroring these layouts can
 * check its mirror rather than discover a mismatch as corrupted fields. Takes
 * a LocalMotionPlannerStruct; returns zero for anything it does not know.
 */
LOCALMOTION_API uint64_t localmotion_planner_struct_size(uint32_t which);

/* Which structure localmotion_planner_struct_size() is asked about. A search
 * that ships its own structures continues this numbering in its own header, so
 * one call answers for the generic planner and for the search. */
enum LocalMotionPlannerStruct {
    LOCALMOTION_STRUCT_ADMISSION_FACTS = 0,
    /* 1 to 7 are the search's. */
    LOCALMOTION_STRUCT_LAYOUT_REUSE_PROBLEM = 8,
    LOCALMOTION_STRUCT_LAYOUT_REUSE_RESULT = 9,
};

LOCALMOTION_API LocalMotionStatus localmotion_place_lifetimes(
    const LocalMotionPlacementProblem *problem,
    LocalMotionPlacementResult *result
);

/* For an executable layout, two leases conflict if they overlap in predicted
 * device time or in dispatch allocation order. Identities use the same input
 * order as lifetimes. A serial task program retains timing-only placement
 * and its usual reuse certificate. With no program, check both intervals. */
LOCALMOTION_API LocalMotionStatus localmotion_place_admitted_lifetimes(
    const LocalMotionPlacementProblem *problem,
    const LocalMotionLeaseIdentity *identities,
    const LocalMotionSimulationProgram *program,
    LocalMotionPlacementResult *result
);

#ifdef __cplusplus
}
#endif

#endif
