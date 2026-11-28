#ifndef LOCALMOTION_STATUS_H
#define LOCALMOTION_STATUS_H

#include <stdint.h>

#include <localmotion/localmotion.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * One status vocabulary for the whole library.
 *
 * Three codes every component shares take 0, 1 and 2; each component's own
 * codes occupy a band of their own. So a status decodes to exactly one
 * meaning without knowing which component produced it.
 */
typedef enum LocalMotionStatus {
    LOCALMOTION_STATUS_OK = 0,
    LOCALMOTION_STATUS_INVALID_ARGUMENT = 1,
    /* The library failed at something that was not the caller's request:
     * memory it could not obtain, or an invariant it could not hold. */
    LOCALMOTION_STATUS_INTERNAL_FAILURE = 2,

    /* Planning, 10-19. */
    LOCALMOTION_STATUS_NO_FEASIBLE_CANDIDATE = 10,
    LOCALMOTION_STATUS_PLANNER_INTERNAL_ERROR = 11,
    LOCALMOTION_STATUS_ANALYTIC_INFEASIBLE = 12,

    /* Simulation, 20-39. */
    LOCALMOTION_STATUS_INITIAL_DEVICE_CAPACITY = 20,
    LOCALMOTION_STATUS_INITIAL_SPILL_CAPACITY = 21,
    LOCALMOTION_STATUS_TASK_INPUT_DEADLOCK = 22,
    LOCALMOTION_STATUS_TASK_DEVICE_CAPACITY = 23,
    LOCALMOTION_STATUS_FETCH_DEVICE_CAPACITY = 24,
    LOCALMOTION_STATUS_EVICT_SPILL_CAPACITY = 25,
    LOCALMOTION_STATUS_TRANSFER_DEADLOCK = 26,
    LOCALMOTION_STATUS_INVALID_RELEASE = 27,
    LOCALMOTION_STATUS_RELEASE_TRANSFER_CONFLICT = 28,
    LOCALMOTION_STATUS_INVALID_EVICT = 29,
    LOCALMOTION_STATUS_INVALID_FETCH = 30,
    LOCALMOTION_STATUS_FINAL_RESIDENCY = 31,
    LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR = 32,
    LOCALMOTION_STATUS_INVALID_WRITE_BACK = 33,

    /* Execution, 40-79. */
    LOCALMOTION_STATUS_OUT_OF_MEMORY = 40,
    LOCALMOTION_STATUS_NO_PROGRESS = 41,
    LOCALMOTION_STATUS_INVALID_STATE = 42,
    LOCALMOTION_STATUS_PLAN_VIOLATION = 43,
    LOCALMOTION_STATUS_BACKEND_FAILURE = 44,
    LOCALMOTION_STATUS_WORKER_FAILURE = 45,
    LOCALMOTION_STATUS_CLOSED = 46,
    LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED = 47,
    LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH = 48,
    /* The thing asked for is optional and this implementation does not provide
     * it. Not a failure and not a bad argument: the caller asked a reasonable
     * question of something entitled not to answer, and needs to tell that
     * apart from an answer of zero. */
    LOCALMOTION_STATUS_UNSUPPORTED = 49,

    /* Replaying a schedule's operations, 80-89. */
    LOCALMOTION_STATUS_REPLAY_INFEASIBLE = 80,
    LOCALMOTION_STATUS_INVALID_OPERATIONS = 81,
} LocalMotionStatus;

/* One sentence for any status, from any component. */
LOCALMOTION_API const char *localmotion_status_string(
    LocalMotionStatus status
);

#ifdef __cplusplus
}
#endif

#endif
