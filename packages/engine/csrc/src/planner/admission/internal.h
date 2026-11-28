#ifndef LOCALMOTION_PLANNER_ADMISSION_INTERNAL_H
#define LOCALMOTION_PLANNER_ADMISSION_INTERNAL_H

#include <stdint.h>

#include <localmotion/admission_replay.h>
#include <localmotion/planner.h>

typedef enum LocalMotionAdmissionBoundaryKind {
    LOCALMOTION_ADMISSION_BOUNDARY_INITIAL = 0,
    LOCALMOTION_ADMISSION_BOUNDARY_TASK_START = 1,
    LOCALMOTION_ADMISSION_BOUNDARY_TASK_COMPLETION = 2,
    LOCALMOTION_ADMISSION_BOUNDARY_ACTION_TRIGGER = 3,
    LOCALMOTION_ADMISSION_BOUNDARY_ACTION_COMPLETION = 4,
} LocalMotionAdmissionBoundaryKind;

typedef struct LocalMotionAdmissionAnnotation {
    uint32_t index;
    uint8_t boundary;
} LocalMotionAdmissionAnnotation;

/* Why a lease exists. The boundary above says where an operation sits in the
 * step; this says what it is for, which is what lifetime construction and the
 * fixed/dynamic split need. Declaration order matches `_PURPOSES` in
 * `localmotion.planning.memory_search.admission.layout.lifetimes`, which decodes these codes
 * into `AdmissionReplayPurpose`. */
typedef enum LocalMotionAdmissionPurpose {
    LOCALMOTION_ADMISSION_PURPOSE_INITIAL_OBJECT = 0,
    LOCALMOTION_ADMISSION_PURPOSE_TASK_WORKSPACE = 1,
    LOCALMOTION_ADMISSION_PURPOSE_TASK_OUTPUT = 2,
    LOCALMOTION_ADMISSION_PURPOSE_MUTATION_REPLACEMENT = 3,
    LOCALMOTION_ADMISSION_PURPOSE_RELEASE = 4,
    LOCALMOTION_ADMISSION_PURPOSE_EVICTION = 5,
    LOCALMOTION_ADMISSION_PURPOSE_FETCH_DESTINATION = 6,
    LOCALMOTION_ADMISSION_PURPOSE_TERMINAL_COMPLETION = 7,
} LocalMotionAdmissionPurpose;

typedef struct LocalMotionPendingRetirement {
    uint64_t lease_id;
    uint64_t dependency_id;
    uint32_t completion_index;
    uint8_t completion_boundary;
    uint8_t completion_purpose;
} LocalMotionPendingRetirement;

typedef struct LocalMotionCandidateAdmissionWorkspace {
    LocalMotionAdmissionReplayOperation *operations;
    LocalMotionAdmissionReplayDecision *decisions;
    LocalMotionAdmissionReuseDependency *dependencies;
    LocalMotionAdmissionReplayLiveLease *live_leases;
    LocalMotionAdmissionAnnotation *annotations;
    uint8_t *purposes;
    uint32_t *allocation_offsets;
    uint64_t operation_capacity;
    uint64_t lease_capacity;
    uint64_t dependency_capacity;
    uint64_t reuse_dependency_capacity;

    uint64_t *active_alias_leases;
    uint64_t *new_alias_leases;
    uint64_t *task_allocation_leases;
    uint8_t *task_allocation_live;
    uint32_t *lease_aliases;
    uint64_t *lease_start_operations;
    uint64_t *lease_retire_operations;
    uint64_t *repair_candidate_starts;
    uint64_t *repair_blocked_prefix;
    uint32_t *repair_unremovable_prefix;
    uint32_t *predecessor_actions;
    uint32_t *predecessor_tasks;
    uint8_t *handoff_sources;
    LocalMotionPendingRetirement *pending_retirements;

    int64_t *task_start_deltas;
    int64_t *task_completion_deltas;
    int64_t *action_trigger_deltas;
    int64_t *action_completion_deltas;
    uint32_t *reuse_predecessor_actions;
    uint32_t *reuse_predecessor_tasks;
    uint32_t *reuse_successor_tasks;
    uint32_t *reuse_successor_actions;
    uint32_t action_capacity;
    uint32_t projected_reuse_count;
    LocalMotionSimulationDevice physical_device;

    LocalMotionAdmissionReplayWorkspace *replay;
    uint64_t initial_physical_bytes;
    uint64_t decision_digest;
    uint64_t peak_allocated_bytes;
    uint64_t peak_reserved_bytes;
    uint64_t peak_fragmentation_bytes;
    uint64_t calls;
    uint64_t time_ns;
} LocalMotionCandidateAdmissionWorkspace;

int localmotion_candidate_admission_workspace_create(
    const LocalMotionScheduleContext *context,
    LocalMotionCandidateAdmissionWorkspace *workspace
);

void localmotion_candidate_admission_workspace_destroy(
    LocalMotionCandidateAdmissionWorkspace *workspace
);

LocalMotionStatus localmotion_admit_indexed_schedule(
    const LocalMotionScheduleContext *context,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionCandidateAdmissionWorkspace *workspace,
    LocalMotionSimulationProgram *program,
    LocalMotionAdmissionReplayResult *replay_result
);

/* A running count of everything one schedule has produced so far, and the
 * workspace it is being written into. Each count is also the index the next
 * entry takes, so the tally is both the total and the cursor. `operations.c`
 * fills one; `candidate.c` owns it so it can replay and project the result. */
typedef struct OperationTally {
    LocalMotionCandidateAdmissionWorkspace *workspace;
    uint64_t operation_count;
    uint64_t lease_count;
    uint64_t dependency_count;
    uint64_t pending_count;
    /* Bytes each transfer lane must move. A schedule cannot finish sooner
     * than its busiest lane, so these bound the makespan without simulating. */
    uint64_t fetch_bytes;
    uint64_t evict_bytes;
} OperationTally;

/* facts.c */
int localmotion_admission_counts(
    const LocalMotionScheduleContext *context,
    const LocalMotionIndexedSchedule *schedule,
    uint64_t *lease_count,
    uint64_t *operation_count
);
int localmotion_admission_facts_valid(
    const LocalMotionScheduleContext *context
);
int localmotion_admission_reserve_buffers(
    const LocalMotionScheduleContext *context,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionCandidateAdmissionWorkspace *workspace
);

/* operations.c */
int localmotion_admission_build_operations(
    const LocalMotionScheduleContext *context,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionCandidateAdmissionWorkspace *workspace,
    OperationTally *tally
);

/* The public builder with the caller's workspace instead of a transient
 * one: the operations are built into `workspace`, grown to this schedule if
 * it is smaller, and copied into `result`. A caller placing the schedule it
 * just admitted holds a workspace already sized for it. */
LocalMotionStatus localmotion_build_admission_operations_reusing(
    const LocalMotionSimulationProgram *simulation,
    const LocalMotionAdmissionFacts *admission,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionCandidateAdmissionWorkspace *workspace,
    LocalMotionAdmissionOperations *result
);


#endif
