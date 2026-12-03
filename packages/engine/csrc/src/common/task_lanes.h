#ifndef LOCALMOTION_TASK_LANES_H
#define LOCALMOTION_TASK_LANES_H

#include <localmotion/simulator.h>

static inline int localmotion_same_task_lane(
    const LocalMotionSimulationProgram *program, uint32_t left, uint32_t right
) {
    return program->task_device[left] == program->task_device[right] &&
           program->task_resource_kind[left] == program->task_resource_kind[right] &&
           program->task_resource_lane[left] == program->task_resource_lane[right];
}

static inline uint32_t localmotion_previous_on_task_lane(
    const LocalMotionSimulationProgram *program, uint32_t task
) {
    for (uint32_t previous = task; previous > 0U; --previous) {
        if (localmotion_same_task_lane(program, previous - 1U, task)) {
            return previous - 1U;
        }
    }
    return LOCALMOTION_SIMULATOR_NO_INDEX;
}

#endif
