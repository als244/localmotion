#include <stdint.h>

#include "internal.h"

static int validate_result_buffers(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationResult *result
) {
    return result->task_interval_capacity >= program->task_count &&
        result->transfer_interval_capacity >= program->action_count &&
        result->device_peak_capacity >= program->device_count &&
        (program->task_count == 0U || result->task_intervals != NULL) &&
        (program->action_count == 0U || result->transfer_intervals != NULL) &&
        result->device_peaks != NULL;
}

static LocalMotionStatus finish_failure(
    LocalMotionSimulationWork *work,
    const LocalMotionSimulationResult *result
) {
    LocalMotionStatus status =
        (LocalMotionStatus)result->status;
    localmotion_free_work(work);
    return status;
}

LocalMotionStatus localmotion_simulate(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationResult *result
) {
    return localmotion_simulate_with_phases(program, result, NULL);
}

LocalMotionStatus localmotion_simulate_with_phases(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationResult *result,
    LocalMotionPhaseTrace *trace
) {
    if (result == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    localmotion_initialize_result(result);
    if ((trace != NULL && trace->capacity != 0U && trace->intervals == NULL) ||
        !localmotion_validate_program(program) ||
        !validate_result_buffers(program, result)) {
        result->status = LOCALMOTION_STATUS_INVALID_ARGUMENT;
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionSimulationWork work = {0};
    if (!localmotion_allocate_work(program, &work)) {
        localmotion_free_work(&work);
        result->status = LOCALMOTION_STATUS_INTERNAL_FAILURE;
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    work.phase_trace = trace;
    if (trace != NULL) {
        trace->count = 0U;
    }
    if (!localmotion_initialize_memory(program, &work, result)) {
        return finish_failure(&work, result);
    }
    while (localmotion_has_pending_work(program, &work)) {
        int changed = 1;
        while (changed != 0) {
            changed = localmotion_try_start_transfers(program, &work);
            int launched = localmotion_try_launch_tasks(program, &work, result);
            if (launched < 0) {
                return finish_failure(&work, result);
            }
            changed |= launched;
            /* An action that had nowhere to go waits here rather than
             * failing, so anything that frees memory has to give it another
             * chance -- not just the next task completion. Only then: with
             * nothing waiting, task completion already submits everything
             * that became ready, and retrying here would instead let a
             * transfer start a round earlier than it otherwise would. */
            if (work.submission_deferred != 0U) {
                int submitted = 0;
                if (!localmotion_submit_ready_actions(
                        program, &work, result, &submitted
                    )) {
                    return finish_failure(&work, result);
                }
                changed |= submitted;
            }
        }
        if (!localmotion_has_pending_work(program, &work)) {
            /* The last action went through on a retry, with nothing left
             * to wait for. */
            break;
        }
        localmotion_refresh_transfer_rates(program, &work);
        localmotion_refresh_contention(program, &work);
        uint64_t next = localmotion_next_event_time(program, &work);
        if (next == UINT64_MAX) {
            localmotion_report_deadlock(program, &work, result);
            return finish_failure(&work, result);
        }
        work.now_ns = next;
        if (!localmotion_complete_events(program, &work, result)) {
            return finish_failure(&work, result);
        }
    }
    if (!localmotion_check_final_residency(program, &work, result)) {
        return finish_failure(&work, result);
    }
    result->makespan_ns = work.now_ns;
    result->spill_peak_bytes = work.spill_peak_bytes;
    result->spill_transient_peak_bytes = work.spill_transient_peak_bytes;
    result->spill_transient_end_bytes = work.spill_transient_bytes;
    for (uint32_t device = 0; device < program->device_count; ++device) {
        result->device_peaks[device] = (LocalMotionDevicePeak){
            .object_bytes = work.device_object_peaks[device],
            .workspace_bytes = work.device_workspace_peaks[device],
            .total_bytes = work.device_total_peaks[device],
        };
    }
    result->status = LOCALMOTION_STATUS_OK;
    localmotion_free_work(&work);
    return LOCALMOTION_STATUS_OK;
}
