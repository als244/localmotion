#ifndef LOCALMOTION_SIMULATOR_INTERNAL_H
#define LOCALMOTION_SIMULATOR_INTERNAL_H

#include "localmotion/simulator.h"

enum {
    LOCALMOTION_TASK_UNLAUNCHED = 0,
    LOCALMOTION_TASK_ACTIVE = 1,
    LOCALMOTION_TASK_COMPLETE = 2,
    LOCALMOTION_TRANSFER_UNUSED = 0,
    LOCALMOTION_TRANSFER_QUEUED = 1,
    LOCALMOTION_TRANSFER_ACTIVE = 2,
    LOCALMOTION_TRANSFER_COMPLETE = 3,
};

enum {
    /* The other two lanes are indexed by FETCH and EVICT. */
    LOCALMOTION_FETCH_COLLECTIVE = 2,
    LOCALMOTION_TRANSFER_LANES = 3,
};

typedef struct LocalMotionAliasState {
    uint8_t device_allocated;
    uint8_t device_ready;
    uint8_t spill_allocated;
    uint8_t spill_ready;
    uint8_t fetch_pending;
    uint8_t evict_pending;
    uint8_t write_back_pending;
    uint64_t device_version;
    uint64_t spill_version;
} LocalMotionAliasState;

typedef struct LocalMotionTaskState {
    uint8_t state;
    uint8_t ready_set;
    uint64_t ready_ns;
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t stall_mask;
    long double remaining_work_ns;
    double work_rate;
    uint64_t progress_ns;
    uint32_t task_phase_index;
    uint8_t task_phase_waiting;
} LocalMotionTaskState;

typedef struct LocalMotionTransferState {
    uint8_t state;
    uint8_t direction;
    uint32_t alias;
    uint32_t trigger_task;
    uint32_t device;
    uint32_t sequence;
    uint32_t stall_mask;
    /* The device version a device-to-spill copy carries. */
    uint64_t version;
    uint64_t ready_ns;
    uint64_t start_ns;
    uint64_t end_ns;
    uint64_t payload_start_ns;
    uint64_t remaining_bytes;
    uint64_t remaining_fraction; /* billionths of a byte */
    uint64_t progress_ns;
    uint64_t rate_bytes_per_second;
    uint32_t phase_index;
    uint32_t phase_end;
    uint8_t timed_phase;
    uint8_t awaiting_resource_order;
    uint8_t waiting_for_gather;
    uint64_t resource_order;
    long double remaining_work_ns;
    double work_rate;
    uint64_t work_progress_ns;
} LocalMotionTransferState;

typedef struct LocalMotionSimulationWork {
    LocalMotionPhaseTrace *phase_trace;
    LocalMotionAliasState *aliases;
    LocalMotionTaskState *tasks;
    uint32_t *lane_successors;
    uint64_t *lane_heads;
    uint64_t *active_tasks;
    uint32_t task_word_count;
    LocalMotionTransferState *transfers;
    /* The reuse dependencies indexed by successor, as offsets into a list of
     * predecessor actions: whether a task or an action may start reads only
     * its own predecessors rather than every dependency in the program. */
    uint32_t *task_reuse_offsets;
    uint32_t *task_reuse_predecessors;
    uint32_t *action_reuse_offsets;
    uint32_t *action_reuse_predecessors;
    /* Where a value is still needed after a release: the last task that
     * reads each alias (NO_INDEX when none) and whether the final residency
     * names it. */
    uint32_t *alias_last_reader;
    uint8_t *alias_final_required;
    /* Whether an alias's spill lease outlives the schedule: the initial or
     * final residency places it in spill, or it retains its spill copy.
     * Such a lease is held from the schedule's start to its end; every
     * other spill lease is transient. */
    uint8_t *alias_spill_persistent;
    int32_t (*active_transfers)[LOCALMOTION_TRANSFER_LANES];
    uint32_t *fetch_cursor;
    uint32_t *evict_cursor;
    uint32_t *fetch_sequence;
    uint32_t *evict_sequence;
    uint64_t *device_object_bytes;
    uint64_t *device_workspace_bytes;
    uint64_t *device_physical_bytes;
    uint64_t *device_object_peaks;
    uint64_t *device_workspace_peaks;
    uint64_t *device_total_peaks;
    uint64_t spill_bytes;
    uint64_t spill_peak_bytes;
    /* The part of spill_bytes held by transient leases. */
    uint64_t spill_transient_bytes;
    uint64_t spill_transient_peak_bytes;
    uint64_t now_ns;
    uint32_t completed_tasks;
    uint32_t submitted_actions;
    /* An action is waiting for room. Only then does submission need
       retrying on something other than a task completing, and only then
       should the retry be allowed to change when a transfer starts. */
    uint32_t submission_deferred;
    uint32_t pending_transfers;
    uint64_t *transfer_resource_free_ns;
    uint64_t *transfer_resource_completed;
    uint64_t *task_phase_orders;
} LocalMotionSimulationWork;

static inline uint64_t localmotion_alias_spill_bytes(
    const LocalMotionSimulationProgram *program, uint32_t alias
) {
    return program->alias_spill_size_bytes == NULL
        ? program->alias_size_bytes[alias] : program->alias_spill_size_bytes[alias];
}

/* A spill lease an alias took (+1) or freed (-1): the transient count
 * follows when the lease is transient. It never exceeds spill_bytes, whose
 * own update is checked, so neither direction can wrap. */
static inline void localmotion_count_transient_spill(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    uint32_t alias,
    int direction
) {
    if (work->alias_spill_persistent[alias] != 0U) {
        return;
    }
    uint64_t bytes = localmotion_alias_spill_bytes(program, alias);
    if (direction > 0) {
        work->spill_transient_bytes += bytes;
    } else {
        work->spill_transient_bytes -= bytes;
    }
}

int localmotion_order_resource_phases(const LocalMotionSimulationProgram *, LocalMotionSimulationWork *);
int localmotion_phase_task_free(const LocalMotionSimulationProgram *, const LocalMotionSimulationWork *, uint32_t);
int localmotion_computing_task(const LocalMotionSimulationProgram *, const LocalMotionTaskState *, uint32_t);
void localmotion_start_task_phases(const LocalMotionSimulationProgram *, LocalMotionSimulationWork *, uint32_t);
int localmotion_advance_task_phase(const LocalMotionSimulationProgram *, LocalMotionSimulationWork *, uint32_t);
void localmotion_refresh_task_phases(const LocalMotionSimulationProgram *, LocalMotionSimulationWork *);
void localmotion_refresh_contention(const LocalMotionSimulationProgram *, LocalMotionSimulationWork *);

void localmotion_start_transfer_timing(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionTransferState *transfer,
    uint64_t now
);

int localmotion_advance_transfer_phase(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionTransferState *transfer
);

void localmotion_copy_rates(
    const LocalMotionSimulationProgram *, const LocalMotionSimulationWork *,
    uint32_t device, int fetching, int evicting, uint64_t *fetch_rate, uint64_t *evict_rate
);
void localmotion_refresh_transfer_rates(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work
);

int localmotion_add_overflow_u64(
    uint64_t left,
    uint64_t right,
    uint64_t *result
);

int localmotion_validate_program(
    const LocalMotionSimulationProgram *program
);

void localmotion_initialize_result(LocalMotionSimulationResult *result);

void localmotion_set_error(
    LocalMotionSimulationResult *result,
    LocalMotionStatus status,
    const LocalMotionSimulationWork *work,
    uint32_t task,
    uint32_t alias,
    uint32_t device
);

void localmotion_record_capacity_violation(
    LocalMotionSimulationResult *result,
    const LocalMotionSimulationWork *work,
    uint8_t reason,
    uint32_t task,
    uint32_t alias,
    uint32_t device,
    uint8_t location,
    uint64_t capacity,
    uint64_t used,
    uint64_t requested
);

void localmotion_set_capacity_error(
    LocalMotionSimulationResult *result,
    LocalMotionStatus status,
    const LocalMotionSimulationWork *work,
    uint32_t task,
    uint32_t alias,
    uint32_t device,
    uint8_t location,
    uint64_t capacity,
    uint64_t used,
    uint64_t requested
);

int localmotion_allocate_work(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work
);

void localmotion_free_work(LocalMotionSimulationWork *work);

void localmotion_update_peaks(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work
);

int localmotion_initialize_memory(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
);

int localmotion_task_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task,
    uint64_t *ready_ns
);

int localmotion_inputs_ready(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task
);

int localmotion_try_launch_tasks(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
);

uint64_t localmotion_device_used_bytes(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device
);

int localmotion_resolve_physical_delta(
    const LocalMotionSimulationProgram *program,
    const int64_t *deltas,
    uint32_t index,
    int64_t default_delta,
    int64_t *result
);

int localmotion_physical_delta_fits(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device,
    int64_t delta
);

int localmotion_apply_physical_delta(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    uint32_t device,
    int64_t delta
);

int localmotion_task_reuse_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task
);

int localmotion_action_reuse_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t action
);

int localmotion_complete_task(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result,
    uint32_t task
);

int localmotion_submit_ready_actions(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result,
    int *submitted
);

int localmotion_try_start_transfers(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work
);

int localmotion_complete_transfer(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result,
    uint32_t device,
    uint8_t lane
);

int localmotion_has_pending_work(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work
);

uint64_t localmotion_next_event_time(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work
);

int localmotion_complete_events(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
);

int localmotion_report_deadlock(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
);

int localmotion_check_final_residency(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
);

#endif
