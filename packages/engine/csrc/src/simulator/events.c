#include <stdint.h>

#include "internal.h"

uint64_t localmotion_next_event_time(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work
) {
    uint64_t next = UINT64_MAX;
    for (uint32_t word = 0U; word < work->task_word_count; ++word) {
        uint64_t active = work->active_tasks[word];
        while (active != 0U) {
            uint32_t bit = (uint32_t)__builtin_ctzll(active);
            uint32_t task = word * 64U + bit;
            active &= active - 1U;
            if (work->tasks[task].end_ns < next) {
                next = work->tasks[task].end_ns;
            }
        }
    }
    for (uint32_t device = 0; device < program->device_count; ++device) {
        for (uint32_t lane = 0; lane < LOCALMOTION_TRANSFER_LANES; ++lane) {
            int32_t index = work->active_transfers[device][lane];
            if (index < 0) continue;
            const LocalMotionTransferState *transfer = &work->transfers[index];
            if (transfer->payload_start_ns > work->now_ns &&
                transfer->payload_start_ns < next) {
                next = transfer->payload_start_ns;
            }
            if (transfer->end_ns < next) next = transfer->end_ns;
        }
    }
    return next;
}

int localmotion_complete_events(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
) {
    /* Retire the older gather before its successor at the same timestamp. */
    const uint8_t order[] = {
        LOCALMOTION_FETCH_COLLECTIVE, LOCALMOTION_TRANSFER_FETCH, LOCALMOTION_TRANSFER_EVICT
    };
    for (uint32_t i = 0; i < LOCALMOTION_TRANSFER_LANES; ++i) {
        const uint8_t lane = order[i];
        for (uint32_t device = 0; device < program->device_count; ++device) {
            const int32_t *slots = work->active_transfers[device];
            int32_t index = slots[lane];
            if (index < 0) continue;
            LocalMotionTransferState *transfer = &work->transfers[index];
            if (transfer->waiting_for_gather && slots[LOCALMOTION_FETCH_COLLECTIVE] < 0) {
                transfer->end_ns = work->now_ns;
            }
            if (transfer->end_ns == work->now_ns &&
                !localmotion_complete_transfer(program, work, result, device, lane)) {
                return 0;
            }
        }
    }
    for (uint32_t word = 0U; word < work->task_word_count; ++word) {
        uint64_t active = work->active_tasks[word];
        while (active != 0U) {
            uint32_t bit = (uint32_t)__builtin_ctzll(active);
            uint32_t task = word * 64U + bit;
            active &= active - 1U;
            if (work->tasks[task].end_ns == work->now_ns &&
                !localmotion_advance_task_phase(program, work, task) &&
                !localmotion_complete_task(program, work, result, task)) {
                return 0;
            }
        }
    }
    return 1;
}

int localmotion_has_pending_work(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work
) {
    if (work->completed_tasks < program->task_count ||
        work->submitted_actions < program->action_count ||
        work->pending_transfers != 0U) {
        return 1;
    }
    return 0;
}
