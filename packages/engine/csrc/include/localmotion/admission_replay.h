#ifndef LOCALMOTION_ADMISSION_REPLAY_H
#define LOCALMOTION_ADMISSION_REPLAY_H

#include <stdint.h>

#include <localmotion/localmotion.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOCALMOTION_ADMISSION_REPLAY_NO_ID UINT64_MAX

/* Replay statuses are in the shared vocabulary; see <localmotion/status.h>. */

/*
 * Operations describe ownership transitions, not transfer semantics. A route,
 * task, or other consumer may reserve a lease and later acquire it.
 */
typedef enum LocalMotionAdmissionReplayOperationKind {
    LOCALMOTION_ADMISSION_REPLAY_ACQUIRE = 0,
    LOCALMOTION_ADMISSION_REPLAY_BEGIN_RETIREMENT = 1,
    LOCALMOTION_ADMISSION_REPLAY_PUBLISH_DEPENDENCY = 2,
    LOCALMOTION_ADMISSION_REPLAY_RESERVE = 3,
    LOCALMOTION_ADMISSION_REPLAY_ACQUIRE_RESERVED = 4,
    LOCALMOTION_ADMISSION_REPLAY_COMPLETE_RETIREMENT = 5,
    LOCALMOTION_ADMISSION_REPLAY_RELEASE = 6,
} LocalMotionAdmissionReplayOperationKind;

typedef enum LocalMotionAdmissionReplayLeaseState {
    LOCALMOTION_ADMISSION_REPLAY_LEASE_FREE = 0,
    LOCALMOTION_ADMISSION_REPLAY_LEASE_IN_USE = 1,
    LOCALMOTION_ADMISSION_REPLAY_LEASE_RETIRE_PENDING = 2,
    LOCALMOTION_ADMISSION_REPLAY_LEASE_RESERVED = 3,
    LOCALMOTION_ADMISSION_REPLAY_LEASE_SUCCESSOR_RESERVED = 4,
    LOCALMOTION_ADMISSION_REPLAY_LEASE_PREDECESSOR_TRANSFERRED = 5,
} LocalMotionAdmissionReplayLeaseState;

typedef struct LocalMotionAdmissionReplayOperation {
    uint64_t sequence;
    uint64_t lease_id;
    uint64_t dependency_id;
    uint64_t bytes;
    uint64_t alignment;
    uint8_t kind;
    uint8_t dependency_expected;
} LocalMotionAdmissionReplayOperation;

typedef struct LocalMotionAdmissionReplayProgram {
    uint32_t abi_version;
    uint64_t capacity_bytes;
    uint64_t minimum_alignment;
    /*
     * Zero preserves ordinary low-address best fit.  Otherwise requests at
     * least this large split the selected free range from its high end.  The
     * policy keeps one globally coalescing free space; it does not partition or
     * reserve capacity for either size class.
     */
    uint64_t large_request_threshold_bytes;
    uint64_t lease_count;
    uint64_t dependency_count;
    const LocalMotionAdmissionReplayOperation *operations;
    uint64_t operation_count;
} LocalMotionAdmissionReplayProgram;

/* One deterministic allocator decision, aligned one-to-one with an operation. */
typedef struct LocalMotionAdmissionReplayDecision {
    uint64_t operation_index;
    uint64_t sequence;
    uint64_t lease_id;
    uint64_t predecessor_lease_id;
    uint64_t dependency_id;
    uint64_t offset;
    uint64_t requested_bytes;
    uint64_t charged_bytes;
    int64_t physical_bytes_delta;
    uint8_t resulting_state;
} LocalMotionAdmissionReplayDecision;

/* A consumer must not use the successor until this dependency completes. */
typedef struct LocalMotionAdmissionReuseDependency {
    uint64_t predecessor_lease_id;
    uint64_t successor_lease_id;
    uint64_t dependency_id;
    uint64_t consumer_operation_index;
} LocalMotionAdmissionReuseDependency;

/* Exact physical allocation ledger at the first infeasible operation. */
typedef struct LocalMotionAdmissionReplayLiveLease {
    uint64_t lease_id;
    uint64_t offset;
    uint64_t requested_bytes;
    uint64_t charged_bytes;
    uint8_t state;
} LocalMotionAdmissionReplayLiveLease;

typedef struct LocalMotionAdmissionReplayResult {
    uint32_t status;
    uint64_t error_operation_index;
    uint64_t error_lease_id;
    uint64_t error_requested_bytes;
    uint64_t error_free_bytes;
    uint64_t error_largest_free_range_bytes;
    uint64_t peak_allocated_bytes;
    uint64_t peak_reserved_bytes;
    uint64_t peak_fragmentation_bytes;
    uint64_t final_allocated_bytes;
    uint64_t final_reserved_bytes;
    uint64_t final_largest_free_range_bytes;
    uint64_t decision_digest;

    LocalMotionAdmissionReplayDecision *decisions;
    uint64_t decision_capacity;
    uint64_t decision_count;
    LocalMotionAdmissionReuseDependency *dependencies;
    uint64_t dependency_capacity;
    uint64_t dependency_result_count;
    LocalMotionAdmissionReplayLiveLease *live_leases;
    uint64_t live_lease_capacity;
    uint64_t live_lease_count;
} LocalMotionAdmissionReplayResult;

/*
 * Opaque reusable scratch storage for repeated replay. A workspace owns no
 * backend memory and performs no I/O. It is not thread-safe: one caller may
 * use a workspace at a time, while distinct workspaces are independent.
 */
typedef struct LocalMotionAdmissionReplayWorkspace
    LocalMotionAdmissionReplayWorkspace;

/*
 * Replays one ordered operation sequence through the same policy
 * LocalMotionMemoryPool runs. Input and output buffers are borrowed for the
 * call. Lease and dependency IDs are contiguous zero-based indices bounded by
 * their respective counts. The function performs no backend operations and
 * owns no storage after it returns.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_admission_replay_run(
    const LocalMotionAdmissionReplayProgram *program,
    LocalMotionAdmissionReplayResult *result
);

/*
 * Allocate all lease, dependency, synchronization, and range-node scratch
 * used by repeated replay. Subsequent run_reusing calls perform no heap
 * allocation when the supplied program fits these capacities.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_admission_replay_workspace_create(
    uint64_t lease_capacity,
    uint64_t dependency_capacity,
    LocalMotionAdmissionReplayWorkspace **workspace
);

LOCALMOTION_API LocalMotionStatus
localmotion_admission_replay_run_reusing(
    const LocalMotionAdmissionReplayProgram *program,
    LocalMotionAdmissionReplayResult *result,
    LocalMotionAdmissionReplayWorkspace *workspace
);

LOCALMOTION_API void
localmotion_admission_replay_workspace_destroy(
    LocalMotionAdmissionReplayWorkspace *workspace
);

#ifdef __cplusplus
}
#endif

#endif
