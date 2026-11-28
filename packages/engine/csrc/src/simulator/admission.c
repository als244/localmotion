#include <limits.h>
#include <stdint.h>

#include "internal.h"

uint64_t localmotion_device_used_bytes(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device
) {
    if (program->use_admission_accounting != 0U) {
        return work->device_physical_bytes[device];
    }
    return work->device_object_bytes[device] +
        work->device_workspace_bytes[device];
}

int localmotion_resolve_physical_delta(
    const LocalMotionSimulationProgram *program,
    const int64_t *deltas,
    uint32_t index,
    int64_t default_delta,
    int64_t *result
) {
    if (result == NULL) {
        return 0;
    }
    if (program->use_admission_accounting != 0U &&
        deltas[index] != INT64_MIN) {
        *result = deltas[index];
    } else {
        *result = default_delta;
    }
    return 1;
}

int localmotion_physical_delta_fits(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t device,
    int64_t delta
) {
    if (delta <= 0) {
        return 1;
    }
    uint64_t used = localmotion_device_used_bytes(program, work, device);
    uint64_t requested = (uint64_t)delta;
    return requested <= program->devices[device].capacity_bytes &&
        used <= program->devices[device].capacity_bytes - requested;
}

int localmotion_apply_physical_delta(
    const LocalMotionSimulationProgram *program,
    LocalMotionSimulationWork *work,
    uint32_t device,
    int64_t delta
) {
    uint64_t current = work->device_physical_bytes[device];
    if (delta >= 0) {
        uint64_t increase = (uint64_t)delta;
        if (increase > UINT64_MAX - current) {
            return 0;
        }
        work->device_physical_bytes[device] = current + increase;
        return 1;
    }
    uint64_t decrease = (uint64_t)(-(delta + 1)) + 1U;
    if (decrease > current) {
        return 0;
    }
    work->device_physical_bytes[device] = current - decrease;
    (void)program;
    return 1;
}

static int dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t successor,
    int successor_is_task
) {
    const uint32_t count =
        successor_is_task != 0 ? program->task_count : program->action_count;
    if (program->reuse_dependency_count == 0U || successor >= count) {
        return 1;
    }
    const uint32_t *offsets = successor_is_task != 0
        ? work->task_reuse_offsets
        : work->action_reuse_offsets;
    const uint32_t *predecessors = successor_is_task != 0
        ? work->task_reuse_predecessors
        : work->action_reuse_predecessors;
    for (uint32_t index = offsets[successor]; index < offsets[successor + 1U]; ++index) {
        const uint32_t edge = predecessors[index];
        const uint32_t task = program->reuse_predecessor_tasks == NULL
            ? LOCALMOTION_SIMULATOR_NO_INDEX : program->reuse_predecessor_tasks[edge];
        if (task != LOCALMOTION_SIMULATOR_NO_INDEX) {
            if (work->tasks[task].state != LOCALMOTION_TASK_COMPLETE) {
                return 0;
            }
        } else if (work->transfers[program->reuse_predecessor_actions[edge]].state !=
                   LOCALMOTION_TRANSFER_COMPLETE) {
            return 0;
        }
    }
    return 1;
}

int localmotion_task_reuse_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t task
) {
    return dependencies_complete(program, work, task, 1);
}

int localmotion_action_reuse_dependencies_complete(
    const LocalMotionSimulationProgram *program,
    const LocalMotionSimulationWork *work,
    uint32_t action
) {
    return dependencies_complete(program, work, action, 0);
}
