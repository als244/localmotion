/* Advance isolated work only at the measured rate of the active overlap.
 * Queue waits do not consume work; a participant's rate returns to one as
 * soon as its peer completes. Inputs are immutable and simulation-local. */
#include <stdint.h>

#include "internal.h"

static uint64_t finish(uint64_t now, long double remaining, double rate) {
    if (remaining <= 0.0L) {
        return now;
    }
    long double duration = remaining / rate;
    if (duration >= (long double)(UINT64_MAX - now)) {
        return UINT64_MAX;
    }
    uint64_t rounded = (uint64_t)duration;
    if ((long double)rounded < duration) {
        ++rounded;
    }
    return now + rounded;
}

static int active_modeled_transfer(
    const LocalMotionSimulationProgram *program,
    const LocalMotionTransferState *state
) {
    return state->timed_phase && !state->awaiting_resource_order &&
        program->transfer_overlap_categories[state->phase_index] !=
            LOCALMOTION_SIMULATOR_NO_INDEX;
}

/* A queued phase owns no bandwidth, even while its task is active. */
static uint32_t active_task_category(
    const LocalMotionSimulationProgram *program,
    const LocalMotionTaskState *state,
    uint32_t task
) {
    if (state->task_phase_waiting || !program->task_phase_offsets ||
        program->task_phase_offsets[task] == program->task_phase_offsets[task + 1U]) {
        return 0;
    }
    return program->task_phases[state->task_phase_index].overlap_category;
}

/* Compute and host copies see the same set of active timed phases. Take
   the most restrictive observed rate, without multiplying shared penalties. */
typedef enum ProgressKind {
    COMPUTE, FETCH_ONLY, EVICT_ONLY, FETCH_BOTH, EVICT_BOTH
} ProgressKind;

static double phase_limit(
    const LocalMotionSimulationProgram *program, uint32_t category,
    ProgressKind kind, const double *compute
) {
    if (kind == COMPUTE) return compute[category];
    const LocalMotionCopyOverlap *rates = &program->copy_overlap_rates[category];
    if (kind == FETCH_ONLY) return rates->fetch;
    if (kind == EVICT_ONLY) return rates->evict;
    if (kind == FETCH_BOTH) return rates->concurrent_fetch;
    return rates->concurrent_evict;
}

static double active_rate(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device, ProgressKind kind, const double *compute
) {
    const int32_t *peers = work->active_transfers[device];
    double rate = 1.0;
    for (uint32_t lane = 0; lane < LOCALMOTION_TRANSFER_LANES; ++lane) {
        if (peers[lane] < 0) {
            continue;
        }
        const LocalMotionTransferState *peer = &work->transfers[peers[lane]];
        if (active_modeled_transfer(program, peer)) {
            uint32_t category = program->transfer_overlap_categories[
                peer->phase_index
            ];
            double candidate = phase_limit(program, category, kind, compute);
            if (candidate < rate) {
                rate = candidate;
            }
        }
    }
    for (uint32_t word = 0; word < work->task_word_count; ++word) {
        uint64_t active = work->active_tasks[word];
        while (active) {
            uint32_t peer = word * 64U + (uint32_t)__builtin_ctzll(active);
            active &= active - 1U;
            if (program->task_device[peer] != device) {
                continue;
            }
            uint32_t category = active_task_category(program, &work->tasks[peer], peer);
            if (category) {
                double candidate = phase_limit(program, category - 1U, kind, compute);
                if (candidate < rate) {
                    rate = candidate;
                }
            }
        }
    }
    return rate;
}

static double task_rate(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work, uint32_t task
) {
    uint64_t row = (uint64_t)program->task_overlap_measurements[task] *
        program->overlap_category_count;
    return active_rate(
        program, work, program->task_device[task], COMPUTE, program->task_overlap_rates + row
    );
}

static uint64_t scaled_rate(uint64_t base, double fraction) {
    if (fraction >= 1.0) return base;
    uint64_t result = (uint64_t)((long double)base * fraction);
    return result ? result : 1U;
}

void localmotion_copy_rates(
    const LocalMotionSimulationProgram *program, const LocalMotionSimulationWork *work,
    uint32_t device, int fetching, int evicting, uint64_t *fetch_rate, uint64_t *evict_rate
) {
    if (fetching) {
        *fetch_rate = scaled_rate(*fetch_rate, active_rate(
            program, work, device, evicting ? FETCH_BOTH : FETCH_ONLY, NULL
        ));
    }
    if (evicting) {
        *evict_rate = scaled_rate(*evict_rate, active_rate(
            program, work, device, fetching ? EVICT_BOTH : EVICT_ONLY, NULL
        ));
    }
}

static int copying(const LocalMotionSimulationWork *work, int32_t slot) {
    return slot >= 0 && !work->transfers[slot].timed_phase &&
        work->transfers[slot].rate_bytes_per_second != 0U;
}

static double transfer_rate(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device,
    uint32_t category
) {
    double rate = 1.0;
    if (program->copy_overlap_rates) {
        const int32_t *peers = work->active_transfers[device];
        int fetch = copying(work, peers[LOCALMOTION_TRANSFER_FETCH]);
        int evict = copying(work, peers[LOCALMOTION_TRANSFER_EVICT]);
        const LocalMotionCopyOverlap *r = &program->copy_overlap_rates[category];
        if (fetch && evict) rate = r->during_both;
        else if (fetch) rate = r->during_fetch;
        else if (evict) rate = r->during_evict;
    }
    for (uint32_t word = 0; word < work->task_word_count; ++word) {
        uint64_t active = work->active_tasks[word];
        while (active != 0U) {
            uint32_t task = word * 64U + (uint32_t)__builtin_ctzll(active);
            active &= active - 1U;
            if (program->task_device[task] != device ||
                !localmotion_computing_task(program, &work->tasks[task], task)) {
                continue;
            }
            uint64_t row = (uint64_t)program->task_overlap_measurements[task] *
                program->overlap_category_count;
            double candidate = program->transfer_overlap_rates[row + category];
            if (candidate < rate) {
                rate = candidate;
            }
        }
    }
    return rate;
}

void localmotion_refresh_contention(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work
) {
    if (program->overlap_category_count == 0U) {
        return;
    }
    for (uint32_t word = 0; word < work->task_word_count; ++word) {
        uint64_t active = work->active_tasks[word];
        while (active != 0U) {
            uint32_t task = word * 64U + (uint32_t)__builtin_ctzll(active);
            active &= active - 1U;
            LocalMotionTaskState *state = &work->tasks[task];
            uint32_t category = active_task_category(program, state, task);
            if (!category && !localmotion_computing_task(program, state, task)) {
                continue;
            }
            state->remaining_work_ns -= (work->now_ns - state->progress_ns) *
                (long double)state->work_rate;
            state->progress_ns = work->now_ns;
            state->work_rate = category
                ? transfer_rate(program, work, program->task_device[task], category - 1U)
                : task_rate(program, work, task);
            state->end_ns = finish(
                work->now_ns, state->remaining_work_ns, state->work_rate
            );
        }
    }
    for (uint32_t device = 0; device < program->device_count; ++device) {
        const int32_t *peers = work->active_transfers[device];
        for (uint32_t lane = 0; lane < LOCALMOTION_TRANSFER_LANES; ++lane) {
            if (peers[lane] < 0) {
                continue;
            }
            LocalMotionTransferState *state = &work->transfers[peers[lane]];
            if (!active_modeled_transfer(program, state)) {
                continue;
            }
            state->remaining_work_ns -=
                (work->now_ns - state->work_progress_ns) *
                (long double)state->work_rate;
            state->work_progress_ns = work->now_ns;
            state->work_rate = transfer_rate(
                program, work, device,
                program->transfer_overlap_categories[state->phase_index]
            );
            state->end_ns = finish(
                work->now_ns, state->remaining_work_ns, state->work_rate
            );
        }
    }
}
