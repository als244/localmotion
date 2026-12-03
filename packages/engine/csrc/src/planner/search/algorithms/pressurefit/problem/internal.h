#ifndef LOCALMOTION_PROBLEM_INTERNAL_H
#define LOCALMOTION_PROBLEM_INTERNAL_H

/*
 * One PressureFit problem: everything the search reads, derived once.
 *
 * A problem is prepared before any candidate is placed, and nothing in it
 * changes while the search runs. Buffers holds the arrays it owns; facts
 * derives what the program says about its tasks and aliases; floor proves
 * the residency the plan cannot go below; placement chooses what starts
 * resident; and search is the entry the caller reaches all of it through.
 */

#include "../../../../../common/platform.h"
#include "../../../../internal.h"
#include "../candidates_internal.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct PreparedProblem {
    LocalMotionPressureFitResidencyProblem residency;
    LocalMotionPressureFitProblem problem;

    int8_t *initial_location;
    int8_t *final_location;
    /* Per alias, the boundaries the program touches it at: the anchors, the
       output reservations and the writes. Everything the search knows about
       an alias's boundaries is one of these lists. */
    LocalMotionPressureFitResidencySparseLists sparse;
    uint32_t *first_input_task;
    uint64_t *fetch_runtime_ns;
    uint64_t *evict_runtime_ns;
    uint64_t *task_finish_ns;
    uint64_t *task_ideal_end_ns;
    uint64_t *device_capacity_bytes;
    uint64_t *boundary_capacity_bytes;
    /* The seed residency: each alias resident over the hull of its anchors,
       one span. Built once here and read by every worker. */
    LocalMotionResidency seed;

    uint8_t *produced;
    uint8_t *seen_input;
    uint64_t *required_bytes;
    /* Which aliases the reducer may cut; for the ones it may not, the
       trigger of their one fetch, the resident slice reserved for them
       (bytes per device), and what they add up to. The eligibility and the
       slice move to the result once evaluation is done. */
    uint8_t *evict_eligible;
    uint32_t *fixed_fetch_trigger;
    uint64_t *resident_slice_bytes;
    uint32_t evict_ineligible_aliases;
    uint64_t evict_ineligible_bytes;

    uint8_t failure_kind;
    uint32_t error_device;
    uint32_t error_alias;
    int32_t error_boundary;
    uint64_t failure_required_bytes;
    uint64_t failure_capacity_bytes;
} PreparedProblem;

int localmotion_problem_allocate_prepared_buffers(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);

void localmotion_problem_prepared_problem_destroy(PreparedProblem *prepared);

int localmotion_problem_add_u64(uint64_t left, uint64_t right, uint64_t *result);

int localmotion_problem_program_problem_valid(
    const LocalMotionIndexedProblem *problem,
    const LocalMotionPressureFitOptions *options
);

int localmotion_problem_bind_residency(
    uint32_t alias_count,
    uint32_t value_count,
    const uint32_t *aliases,
    const uint8_t *locations,
    int8_t *destination
);

LocalMotionStatus localmotion_problem_derive_task_facts(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);

LocalMotionStatus localmotion_problem_finalize_boundary_capacities(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);

LocalMotionStatus localmotion_problem_finalize_alias_facts(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);

LocalMotionStatus localmotion_problem_validate_required_floor(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);

LocalMotionStatus localmotion_problem_reserve_resident_slice(
    const LocalMotionIndexedProblem *source,
    const LocalMotionPressureFitOptions *options,
    PreparedProblem *prepared
);

int localmotion_problem_build_anchor_seed(
    const LocalMotionSimulationProgram *program,
    PreparedProblem *prepared
);


#endif  /* LOCALMOTION_PROBLEM_INTERNAL_H */
