#ifndef LOCALMOTION_PLANNER_INTERNAL_H
#define LOCALMOTION_PLANNER_INTERNAL_H

#include <localmotion/planner.h>

/* Generic schedule helpers, in `search/toolkit/`. Neither knows which
 * search placed the schedule it is handed. */

/* Overlay a schedule onto its topology, giving the program to simulate. */
void localmotion_bind_indexed_schedule(
    const LocalMotionSimulationProgram *topology,
    const LocalMotionIndexedSchedule *schedule,
    LocalMotionSimulationProgram *program
);

void localmotion_schedule_digest(
    const LocalMotionScheduleContext *context,
    const LocalMotionIndexedSchedule *schedule,
    uint8_t digest[LOCALMOTION_PLANNER_DIGEST_BYTES]
);

#endif
