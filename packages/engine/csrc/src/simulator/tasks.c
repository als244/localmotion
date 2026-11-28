#include <stdint.h>

#include "internal.h"

int localmotion_task_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task,
    uint64_t *ready_ns
) {
    uint64_t ready = 0U;
    uint32_t begin = program->dependency_offsets[task];
    uint32_t end = program->dependency_offsets[task + 1U];
    for (uint32_t index = begin; index < end; ++index) {
        uint32_t dependency = program->dependencies[index];
        if (work->tasks[dependency].state != LOCALMOTION_TASK_COMPLETE) {
            return 0;
        }
        if (work->tasks[dependency].end_ns > ready) {
            ready = work->tasks[dependency].end_ns;
        }
    }
    *ready_ns = ready;
    return 1;
}

int localmotion_inputs_ready(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task
) {
    uint32_t begin = program->input_offsets[task];
    uint32_t end = program->input_offsets[task + 1U];
    for (uint32_t index = begin; index < end; ++index) {
        const LocalMotionAliasState *state =
            &work->aliases[program->input_aliases[index]];
        if (state->device_ready == 0U || state->fetch_pending != 0U ||
            state->evict_pending != 0U) {
            return 0;
        }
    }
    return 1;
}

int localmotion_try_launch_tasks(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result
) {
    int changed = 0;
    for (uint32_t word = 0U; word < work->task_word_count; ++word) {
        uint64_t heads = work->lane_heads[word];
        while (heads != 0U) {
            uint32_t bit = (uint32_t)__builtin_ctzll(heads);
            uint32_t task = word * 64U + bit;
            heads &= heads - 1U;
            LocalMotionTaskState *state = &work->tasks[task];
            uint64_t dependency_ready = 0U;
            if (!localmotion_task_dependencies_complete(
                    program, work, task, &dependency_ready
                )) {
                continue;
            }
            if (state->ready_set == 0U) {
                state->ready_set = 1U;
                state->ready_ns = work->now_ns > dependency_ready
                    ? work->now_ns
                    : dependency_ready;
            }
            if (!localmotion_task_reuse_dependencies_complete(
                    program, work, task
                )) {
                state->stall_mask |= LOCALMOTION_STALL_MEMORY_REUSE;
                continue;
            }
            if (!localmotion_inputs_ready(program, work, task)) {
                state->stall_mask |= LOCALMOTION_STALL_INPUT_RESIDENCY;
                continue;
            }
            uint32_t device = program->task_device[task];
            uint64_t output_bytes = 0U;
            uint32_t output_begin = program->output_offsets[task];
            uint32_t output_end = program->output_offsets[task + 1U];
            int output_overflow = 0;
            for (uint32_t index = output_begin; index < output_end; ++index) {
                uint32_t alias = program->output_aliases[index];
                if (work->aliases[alias].device_allocated == 0U &&
                    localmotion_add_overflow_u64(
                        output_bytes,
                        program->alias_size_bytes[alias],
                        &output_bytes
                    )) {
                    output_overflow = 1;
                    break;
                }
            }
            if (output_overflow != 0) {
                state->stall_mask |= LOCALMOTION_STALL_DEVICE_CAPACITY;
                continue;
            }
            uint64_t logical_requested = 0U;
            if (localmotion_add_overflow_u64(
                    output_bytes,
                    program->task_workspace_bytes[task],
                    &logical_requested
                )) {
                state->stall_mask |= LOCALMOTION_STALL_DEVICE_CAPACITY;
                continue;
            }
            int64_t physical_delta = 0;
            int capacity_fits = 0;
            /* Resolving the delta is separate from whether it fits, so a
             * relaxed run can tell a malformed program from one that merely
             * wants more memory than it has. */
            int resolved = 1;
            if (program->use_admission_accounting != 0U) {
                resolved = logical_requested <= (uint64_t)INT64_MAX &&
                    localmotion_resolve_physical_delta(
                        program,
                        program->task_start_physical_deltas,
                        task,
                        (int64_t)logical_requested,
                        &physical_delta
                    );
                capacity_fits = resolved &&
                    localmotion_physical_delta_fits(
                        program, work, device, physical_delta
                    );
            } else {
                uint64_t used = localmotion_device_used_bytes(
                    program, work, device
                );
                capacity_fits = logical_requested <=
                    program->devices[device].capacity_bytes &&
                    used <= program->devices[device].capacity_bytes -
                        logical_requested;
            }
            if (!capacity_fits) {
                if (resolved &&
                    (state->stall_mask & LOCALMOTION_STALL_DEVICE_CAPACITY)
                        == 0U) {
                    /* Once per task, at the first refusal: how short the
                     * launch was, alongside the stall saying it waited. */
                    localmotion_record_capacity_violation(
                        result,
                        work,
                        LOCALMOTION_CAPACITY_TASK_DEVICE,
                        task,
                        LOCALMOTION_SIMULATOR_NO_INDEX,
                        device,
                        LOCALMOTION_MEMORY_DEVICE,
                        program->devices[device].capacity_bytes,
                        localmotion_device_used_bytes(program, work, device),
                        logical_requested
                    );
                }
                state->stall_mask |= LOCALMOTION_STALL_DEVICE_CAPACITY;
                continue;
            }
            for (uint32_t index = output_begin; index < output_end; ++index) {
                uint32_t alias = program->output_aliases[index];
                LocalMotionAliasState *alias_state = &work->aliases[alias];
                if (alias_state->device_allocated == 0U) {
                    alias_state->device_allocated = 1U;
                    work->device_object_bytes[device] +=
                        program->alias_size_bytes[alias];
                }
                alias_state->device_ready = 0U;
                alias_state->fetch_pending = 0U;
                alias_state->evict_pending = 0U;
                alias_state->write_back_pending = 0U;
                alias_state->spill_ready = 0U;
            }
            work->device_workspace_bytes[device] +=
                program->task_workspace_bytes[task];
            if (program->use_admission_accounting != 0U &&
                !localmotion_apply_physical_delta(
                    program, work, device, physical_delta
                )) {
                localmotion_set_error(
                    result,
                    LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR,
                    work,
                    task,
                    LOCALMOTION_SIMULATOR_NO_INDEX,
                    device
                );
                return -1;
            }
            state->state = LOCALMOTION_TASK_ACTIVE;
            work->lane_heads[word] &= ~(UINT64_C(1) << bit);
            work->active_tasks[word] |= UINT64_C(1) << bit;
            state->start_ns = work->now_ns;
            state->remaining_work_ns = program->task_runtime_ns[task];
            state->progress_ns = work->now_ns;
            state->work_rate = 1.0;
            if (localmotion_add_overflow_u64(
                    work->now_ns,
                    program->task_runtime_ns[task],
                    &state->end_ns
                )) {
                state->end_ns = UINT64_MAX;
            }
            localmotion_start_task_phases(program, work, task);
            localmotion_update_peaks(program, work);
            changed = 1;
        }
    }
    return changed;
}

static int append_task_interval(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result,
    uint32_t task
) {
    if (result->task_interval_count >= result->task_interval_capacity) {
        return 0;
    }
    const LocalMotionTaskState *state = &work->tasks[task];
    result->task_intervals[result->task_interval_count++] =
        (LocalMotionTaskInterval){
            .task = task,
            .ready_ns = state->ready_ns,
            .start_ns = state->start_ns,
            .end_ns = state->end_ns,
            .workspace_bytes = program->task_workspace_bytes[task],
            .stall_mask = state->stall_mask,
        };
    return 1;
}

int localmotion_complete_task(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    LocalMotionSimulationResult *result,
    uint32_t task
) {
    LocalMotionTaskState *task_state = &work->tasks[task];
    uint32_t device = program->task_device[task];
    work->device_workspace_bytes[device] -= program->task_workspace_bytes[task];
    if (program->use_admission_accounting != 0U) {
        if (program->task_workspace_bytes[task] > (uint64_t)INT64_MAX) {
            localmotion_set_error(
                result,
                LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR,
                work,
                task,
                LOCALMOTION_SIMULATOR_NO_INDEX,
                device
            );
            return 0;
        }
        int64_t physical_delta = 0;
        if (!localmotion_resolve_physical_delta(
                program,
                program->task_completion_physical_deltas,
                task,
                -(int64_t)program->task_workspace_bytes[task],
                &physical_delta
            ) || !localmotion_apply_physical_delta(
                program, work, device, physical_delta
            )) {
            localmotion_set_error(
                result,
                LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR,
                work,
                task,
                LOCALMOTION_SIMULATOR_NO_INDEX,
                device
            );
            return 0;
        }
    }
    uint32_t output_begin = program->output_offsets[task];
    uint32_t output_end = program->output_offsets[task + 1U];
    for (uint32_t index = output_begin; index < output_end; ++index) {
        uint32_t alias = program->output_aliases[index];
        work->aliases[alias].device_ready = 1U;
        work->aliases[alias].device_version += 1U;
        work->aliases[alias].spill_ready = 0U;
    }
    uint32_t mutation_begin = program->mutation_offsets[task];
    uint32_t mutation_end = program->mutation_offsets[task + 1U];
    for (uint32_t index = mutation_begin; index < mutation_end; ++index) {
        uint32_t alias = program->mutation_aliases[index];
        work->aliases[alias].device_version +=
            program->mutation_version_deltas[index];
        work->aliases[alias].spill_ready = 0U;
    }
    task_state->state = LOCALMOTION_TASK_COMPLETE;
    uint32_t word = task >> 6U;
    uint64_t mask = UINT64_C(1) << (task & 63U);
    work->active_tasks[word] &= ~mask;
    uint32_t successor = work->lane_successors[task];
    if (successor != LOCALMOTION_SIMULATOR_NO_INDEX) {
        work->lane_heads[successor >> 6U] |=
            UINT64_C(1) << (successor & 63U);
    }
    work->completed_tasks += 1U;
    if (!append_task_interval(program, work, result, task)) {
        localmotion_set_error(
            result,
            LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR,
            work,
            task,
            LOCALMOTION_SIMULATOR_NO_INDEX,
            device
        );
        return 0;
    }
    localmotion_update_peaks(program, work);
    return localmotion_submit_ready_actions(program, work, result, NULL);
}
